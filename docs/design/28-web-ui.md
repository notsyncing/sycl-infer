# 设计 28：Web 交互 UI（sycl-infer-ui）

> 状态：设计稿 v2，未实现。范围：`src/ui/`（Python 后端、前端资源、插件协议、测试、Docker）。
> 本文只描述设计，不改动任何代码。

**v2 相对 v1 的变更**

| # | 变更 | 对应章节 |
|---|---|---|
| 1 | 支持 MCP（工具、stdio/HTTP、命名空间、生命周期） | 5.11.5、6.4、6.5.5 |
| 2 | 暴露 Python 运行时 hook：收到请求时执行可配置脚本，向请求注入内容 | 5.10 |
| 3 | UI 后端改用 Python 3.14（FastAPI + Uvicorn），不再用 C++ | 5.1、5.2、8 |
| 4 | 支持把外部 Python 脚本配置为工具，提供标准插件接口 | 5.11.4 |
| 5 | 内置网页访问工具 `curl` 与命令执行工具 `bash` | 5.11.2、5.11.3 |
| 6 | 单独的 Docker 镜像/编排，运行时指定 router API 地址 | 8、5.2 |
| 7 | 列出已加载的 hook 脚本并支持热刷新（HTTP API + UI 按钮） | 5.10.9 |

---

## 0. 摘要

`sycl-infer-ui` 是一个独立的 Python 3.14 服务（不需要 SYCL/oneDNN），提供：

1. **服务概况**：router 的 `/health`、`/router/status`，各 worker 控制面（JSON-RPC `stats`）的
   设备显存/KV/前缀缓存占用，以及 UI 自己统计的请求与 token 账本。
2. **模型与 worker 清单**：模型元数据、router 状态机、控制面身份合并成一张表。
3. **聊天界面**：会话管理、思考过程、图文/音视频、工具调用（MCP / Python 插件 / 内置
   `curl`、`bash`）、prefill/生成速度。

UI 同时是 OpenAI 兼容入口的轻量反向代理：router 不对外聚合 usage，只有经过 UI 的流量才能
统计"请求数 / 输入 / 输出 / 缓存 token / 命中率"。推荐把 UI 作为唯一入口；直连 router 的流量
仍可服务，但界面会明确标注统计口径。

Python 后端还承担两类可扩展点：

* **运行时 hook**：在请求进入/响应结束时执行可配置的 Python 脚本，脚本可以改写请求
  （注入 system 内容、追加消息、改采样参数、加工具）。
* **工具提供者**：内置 `curl`、`bash`，外部 Python 工具脚本，以及 MCP server 提供的工具。

前端无框架：原生 ES modules + CSS。`marked` 与 `DOMPurify` 由 `package.json` 管理，
esbuild 只负责把这两个依赖打成 `web/vendor.mjs`（生成物不入库）。

---

## 1. 目标与非目标

### 1.1 目标

| # | 目标 | 验收 |
|---|---|---|
| G1 | 展示 router 与每个 worker 的状态、设备显存、KV 池、前缀缓存占用、并发数 | 打开页面即可看到，worker 侧只需现有控制面 |
| G2 | 展示请求数、prompt/completion/cached token、缓存命中率、错误数、TTFT、decode 速度 | 经 UI 的请求全部计数；worker 占用始终可见 |
| G3 | 列出已配置/已加载模型及其 worker 进程、地址、设备组、预算与实际占用 | 与 `/v1/models`、`/router/status`、控制面一致 |
| G4 | 聊天：多会话、流式、思考、工具调用、图文/音视频、参数、停止/重试/分支 | 全部走现有 OpenAI API，不改 engine |
| G5 | 每条回答显示 TTFT、prefill 估算速度、生成速度、token 与缓存命中 | 流式逐条可见，非流式明确标注不可得 |
| G6 | MCP 工具可用 | 配置一个 stdio 和一个 HTTP MCP server，工具出现在选择器并可调用 |
| G7 | 可配置 Python 请求 hook | 示例脚本注入 system 内容后，模型确实看到它（日志/响应头可证） |
| G8 | 外部 Python 脚本可作为工具 | 用标准接口声明 schema，模型调用后返回结果 |
| G9 | 内置 `curl` 与 `bash` 工具 | 网页抓取带 SSRF 防护；bash 默认关闭、可审批执行 |
| G10 | 独立 Docker 镜像，运行时指定 router 地址 | `docker run -e SYCL_INFER_ROUTER_URL=...` 后 UI 可用 |
| G11 | 后端 hermetic 可测（无 GPU、无模型、无外网） | `pytest` 全绿 |
| G12 | 不依赖 SYCL/oneDNN | 纯 Python 镜像，不需要 oneAPI runtime |

### 1.2 非目标

| 不做 | 原因 |
|---|---|
| 启动/停止/重载模型、修改 router 配置 | 生命周期属于 router/supervisor；UI 只读 |
| 多用户、账号体系、服务端会话存储 | HTTP API 本来无鉴权；服务端存对话等于对同端口所有人公开 |
| 训练、微调、模型转换、RAG 知识库 | 与推理 UI 无关 |
| MCP 的 resources / prompts / sampling / elicitation | v1 只做 tools；其余能力需要更多 UI 与安全设计 |
| 为 `bash` 提供真正的沙箱 | Python 层的沙箱不可靠；边界是容器/操作系统。UI 只做审批、超时、输出与环境保护 |
| 精确的 kernel/设备 profiling | 属设备时间线诊断，不是 UI 职责 |
| 在浏览器里直接调用 worker 控制面 | 控制面是 TCP JSON-RPC，带共享密钥，必须由后端持有 |

---

## 2. 现状盘点：能拿到什么，缺什么

| 数据 | 来源 | 现状 |
|---|---|---|
| 模型列表 + `n_ctx/n_vocab/n_layer` | router `GET /v1/models`（worker 自报的 `meta`） | 有 |
| 每模型的 worker 地址、pid、重启次数、状态、设备组、显存预算、KV 上限、slot 数 | router `GET /router/status` | 有 |
| router 就绪与否、各模型状态 | router `GET /health` | 有 |
| 每 worker 的设备显存、KV 池、前缀缓存 VRAM/RAM/disk 记录数、inflight、uptime、RSS、模型身份 | worker 控制面 JSON-RPC `hello` / `stats`（`control_report_to_json`） | 有，但只有 router 在用 |
| 每次请求的 prompt/completion/cached token | worker 响应的 OpenAI `usage`（含 `prompt_tokens_details.cached_tokens`） | 有，但 router 只写日志，无聚合接口 |
| prefill 精确耗时 | 调度器 `pf_ms` 诊断（`PF_SRV_TIME`） | 只在日志，响应里没有 |
| 请求计数、错误计数、TTFT、decode 速度 | 无 | **缺**，需 UI 在代理路径上测 |

结论：服务/worker 的"状态与占用"不需要 router 新能力；"token 与请求账本"必须由 UI 在数据面上测量。
`src/ui` 因此作为入口代理，不改 router/worker 的内部代码。

> 已有的 `python/` 目录是 C ABI 的 Python binding，与本 UI 无关；UI 是独立的 Python 包，
> 不加载 `libsycl_infer`，也不要求 GPU。

---

## 3. 总体架构

### 3.1 推荐部署

```
┌──────────────────────────── 浏览器 SPA ────────────────────────────┐
│  #/dashboard   #/models   #/chat   #/settings                        │
└───────────────┬─────────────────────────────────────────────────────┘
                │ 同源 HTTP / SSE（无 CORS）
                ▼
┌──────────── sycl-infer-ui（Python 3.14，src/ui） ──────────────────┐
│  FastAPI + Uvicorn                                                 │
│  · 静态资源（package data；dev 可 --web-root 读盘）                  │
│  · /ui/api/* 聚合器                                                │
│  · /v1/* 反向代理 + usage/时序采集 + hook 执行                       │
│  · 指标账本（累计计数 + 最近请求环 + 可选落盘）                       │
│  · 工具注册表：curl / bash / Python 插件 / MCP client                │
└───┬──────────────┬──────────────────┬──────────────────────────────┘
    │ HTTP         │ TCP JSON-RPC     │ stdio / HTTP
    │ (Bearer 注入)│ (每 worker)      │
    ▼              ▼                  ▼
┌──────────┐  ┌──────────────┐  ┌──────────────────┐
│ router   │  │ worker 控制面 │  │ MCP servers      │
└────┬─────┘  └──────────────┘  └──────────────────┘
     │ HTTP + SSE
     ▼
  worker（每模型一进程）
```

### 3.2 两种运行模式

| 模式 | 入口 | 统计口径 | 用途 |
|---|---|---|---|
| **A. 统一入口（推荐）** | 客户端与聊天都指向 UI 端口，`/v1/*` 转发到 router | 全部经过 UI 的请求 | 完整 dashboard |
| **B. 旁路观察** | 客户端仍直连 router；UI 只服务自己的页面和聊天 | 只有聊天页发出的请求 | 不想改变现有入口时 |

界面在统计卡片旁显示 `统计范围：经 UI 的请求` 或 `全部请求`，不把 B 模式的数据冒充全量。
worker 的 KV/前缀缓存占用、模型状态在两种模式下都是全量。

### 3.3 为什么浏览器不直接调 router

* router 可能配置 `auth.bearer_tokens`；把 token 放进浏览器等于公开它。
* 控制面是 TCP + 共享密钥，浏览器无法访问。
* 指标需要服务端聚合；浏览器只能看到自己发起的请求。
* 工具（MCP、bash、Python 插件、curl）只能在服务端执行，浏览器不能。
* 后端可以统一注入 `Authorization`、统一处理取消传播和 CORS。

---

## 4. 关键设计决策

| # | 决策 | 理由 | 被否决的替代 |
|---|---|---|---|
| D1 | UI 是独立服务 `sycl-infer-ui`，不塞进 router/worker | 进程边界清楚；无 SYCL；可单独重启；可对接任意 router | 嵌进 router（UI 故障拖垮路由）；嵌进 worker（更糟） |
| D2 | UI 代理 `/v1/*` 并在代理路径上计数 | router 没有聚合接口；usage 已在 SSE 里；只 tee 不重塑 | 解析 router 日志（位置/轮转/缓冲不可靠）；改 router 加 metrics（超出本次范围） |
| D3 | worker 详情来自控制面 | 现有 `stats` 已含设备/KV/前缀缓存/inflight/uptime | 让 router 转发报告（需要改 router） |
| D4 | 会话与附件存浏览器 IndexedDB | 无鉴权；服务端存储等于公开对话；本地优先可导出 | 服务端 SQLite（需要用户与鉴权模型） |
| D5 | 后端 Python 3.14 + FastAPI/Uvicorn/httpx/mcp SDK | 用户指定 Python；异步 I/O 适合代理与子进程；MCP 有官方 SDK | C++ 后端（v1，已弃）；Flask 同步栈（SSE/代理更笨重） |
| D6 | 前端原生 ES modules，无框架；`marked`/`DOMPurify` 走 `package.json` + esbuild 打包 | 依赖由 npm 管理、生成物不入库；应用代码保持无框架 | React/Vue（整套构建链）；把依赖文件直接提交进仓库 |
| D7 | Dashboard 1 Hz 轮询；聊天用 SSE；不用 WebSocket | 数据小、无状态、易测；聊天本身就是 SSE | WebSocket（多一套协议与重连状态机） |
| D8 | prefill 速度标为估算：`prompt_tokens / TTFT` | 客户端只能测首 token 时间，含排队与网络 | 声称精确（无数据）；不显示（不满足需求） |
| D9 | UI 默认只听 loopback；非 loopback 需 token 或显著警告 | 与 worker/server 的既有安全姿态一致 | 默认对外开放 |
| D10 | `/v1/*` 镜像 router 的 CORS；`/ui/api/*` 不设 CORS | 外部客户端仍可跨域调用 OpenAI 面；管理面只允许同源 | 管理面通配 CORS（泄露 worker 账目） |
| D11 | 插件（hook/工具）默认以**子进程 + JSON stdio** 运行，可选 in-process | 可强制超时、可隔离崩溃；同一协议服务 hook 与工具 | 只做 in-process（无法终止卡死脚本）；只做子进程（少了低延迟选项） |
| D12 | 工具执行在服务端，通过 `/ui/api/tools/exec`；`/v1` 仍是纯代理 | 浏览器不能跑 MCP/bash；外部 API 客户端保持标准 OpenAI 语义 | 在 `/v1` 里偷偷执行工具（破坏兼容性） |
| D13 | MCP 用官方 SDK；工具名加命名空间 | 不自己实现协议；多 server 名字冲突必须可解 | 自己写 JSON-RPC MCP 客户端（重复且易漂移） |
| D14 | `curl`、`bash` 默认都需要审批；`bash` 默认关闭 | 两者都是强能力；默认最小权限 | 默认可自动执行（不安全） |
| D15 | Docker 文件放 `docker/Dockerfile.ui` / `docker/compose.ui.yaml`，CI 放 `ci/docker.ui.Jenkinsfile` 并并入 `ci/docker.Jenkinsfile` | 跟随仓库现有的 docker/ci 约定；用户要求单独打包、本地连接 router | 把 Dockerfile 留在 src/ui（与其它镜像不一致） |

---

## 5. 后端设计（Python）

### 5.1 运行时、依赖与约定

* **Python 3.14**（`requires-python = ">=3.14"`）；Docker 基镜像 `python:3.14-slim`。
* Web：**FastAPI** + **Uvicorn**（ASGI，原生支持 `StreamingResponse`）。
* 上游 HTTP：**httpx**（异步、流式、连接池）。
* MCP：官方 **`mcp`** Python SDK（stdio 与 streamable HTTP 客户端）。
* 配置：JSONC（与仓库其它配置一致），自带解析器，不引额外依赖。
* 不使用 free-threaded 构建；I/O 是异步的，CPU 密集脚本在子进程里跑。

`pyproject.toml`（`src/ui/pyproject.toml`）：

```toml
[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "sycl-infer-ui"
version = "0.1.0"
description = "Web dashboard and chat UI for sycl-infer-router"
requires-python = ">=3.14"
dependencies = [
  "fastapi>=0.115",
  "uvicorn[standard]>=0.30",
  "httpx>=0.27",
  "mcp>=1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio>=0.24", "ruff>=0.6"]

[project.scripts]
sycl-infer-ui = "sycl_infer_ui.__main__:main"

[tool.setuptools]
packages = ["sycl_infer_ui", "sycl_infer_ui.plugin", "sycl_infer_ui.tools"]

[tool.setuptools.package-data]
sycl_infer_ui = ["web/**/*", "web/*"]
```

* 依赖由 `pyproject.toml` 声明；可选的 `requirements.lock`（带哈希）用于发布加固，
  当前 Dockerfile 直接 `pip install .`。
* 依赖数量的原则：能 stdlib 就不加包；`fastapi/uvicorn/httpx/mcp` 是仅有的运行时依赖。

### 5.2 进程、命令行与环境变量

入口：`python -m sycl_infer_ui` 或安装后的 `sycl-infer-ui`。

```text
sycl-infer-ui [--config <ui.json>]
              [--router <http://127.0.0.1:8080>]
              [--listen <host:port>]              # 默认 127.0.0.1:9090
              [--router-config <router.json>]     # 可选：worker 控制面地址/令牌
              [--router-token-file <path>]
              [--ui-token-file <path>]
              [--web-root <dir>]                  # 开发：前端资源从磁盘读
              [--metrics-file <path>]
              [--poll-ms <n>]                     # 默认 1000
              [--no-v1-proxy]
              [--check]
```

优先级：**命令行 > 环境变量 > `ui.json` > 默认值**。

| 环境变量 | 对应 |
|---|---|
| `SYCL_INFER_UI_CONFIG` | `--config` |
| `SYCL_INFER_ROUTER_URL` | `--router` |
| `SYCL_INFER_ROUTER_TOKEN` / `SYCL_INFER_ROUTER_TOKEN_FILE` | router Bearer |
| `SYCL_INFER_UI_LISTEN` | `--listen` |
| `SYCL_INFER_UI_TOKEN_FILE` | `--ui-token-file` |
| `SYCL_INFER_ROUTER_CONFIG` | `--router-config` |
| `SYCL_INFER_UI_METRICS_FILE` | `--metrics-file` |
| `SYCL_INFER_UI_WEB_ROOT` | `--web-root` |

* 非 loopback 监听且没有 UI token：打印一行与 `server.cpp` 同款的警告。
* 有 UI token 时 `/ui/api/*` 与 `/v1/*` 要求 `Authorization: Bearer`；`/health` 和静态壳免鉴权。
* 常量时间比较 token（Python 的 `hmac.compare_digest`）。
* `--check`：解析配置、检查静态资源、打印监听地址与工具/MCP 配置概要后退出。

### 5.3 配置文件 `ui.json`

JSON with comments（与 router 相同）；UI 自己的配置和可选的 router 配置分开：

```jsonc
{
  "listen": "127.0.0.1:9090",
  "router": {
    "url": "http://127.0.0.1:8080",
    "token_file": "/run/secrets/router-token",
    // 可选：读取 router 配置以获得 worker 控制面地址与令牌
    "config": "/etc/sycl-infer/router.json",
    "timeout_s": 3600
  },
  "metrics": {
    "file": "/var/lib/sycl-infer/ui-metrics.json",
    "poll_ms": 1000
  },
  "gateway": { "v1_proxy": true },
  "security": {
    "ui_token_file": "/run/secrets/ui-token",
    "allow_private_network": false
  },

  // C API 面端点的兜底（worker 的 capi 条目在 router 配置里时优先）。
  // hook 通过 ctx.capi 拿到解析后的端点。
  "capi": {
    "url": "",                  // 如 "http://127.0.0.1:18083"
    // "token_file": "/run/secrets/capi-token",
    "timeout_s": 120
  },

  // hook / Python 工具脚本的共享运行环境：额外的 import 根与环境变量。
  // 默认不需要配置：UI 自动让脚本 import 到本项目的 sycl_infer 绑定。
  "plugin": {
    "python_path": [],          // 额外 import 根（显式配置优先于自动定位）
    "env": {}                   // 额外环境变量（覆盖透传的 SYCL_INFER_LIB 等）
  },

  // 收到请求时运行的 Python 脚本
  "hooks": {
    "scripts": [
      {
        "name": "inject-context",
        "path": "/opt/ui/hooks/inject_context.py",
        "events": ["before_request"],
        "mode": "subprocess",          // 或 "in_process"
        "timeout_ms": 2000,
        "on_error": "continue",        // 或 "reject"
        "order": 10,
        "match": { "model": ["qwen35-0.8b"] }
      }
    ]
  },

  "tools": {
    "builtin": {
      "curl": { "enabled": true, "approval": "ask", "allow_private": false },
      "bash": {
        "enabled": false,
        "approval": "ask",
        "workdir": "/workspace",
        "timeout_s": 30,
        "max_output_bytes": 262144
      }
    },
    "python": [
      {
        "name": "my-tools",
        "path": "/opt/ui/tools/my_tools.py",
        "mode": "subprocess",
        "timeout_s": 30,
        "env": { "MY_API_KEY": "${MY_API_KEY}" }
      }
    ]
  },

  "mcp": {
    "enabled": true,
    "startup_timeout_s": 30,
    "call_timeout_s": 60,
    "servers": {
      "filesystem": {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "mcp_server_fs", "/workspace"],
        "env": {}
      },
      "docs": {
        "transport": "streamable_http",
        "url": "http://127.0.0.1:3001/mcp",
        "headers": { "Authorization": "Bearer ${DOCS_MCP_TOKEN}" }
      }
    }
  }
}
```

* 字符串里的 `${VAR}` 在加载时从环境展开；展开后的值**永不**出现在 `/ui/api/config` 或日志中。
* 缺省的文件 `chmod 0600` 建议、secret 用挂载文件而不是命令行（与 router 的控制面令牌一致）。
* 未知字段报配置错误（与 router 的校验风格一致），避免拼写错误被静默忽略。

### 5.4 模块划分

```text
src/ui/
  pyproject.toml
  package.json              # 前端依赖（marked、dompurify、esbuild）
  package-lock.json
  ui.example.json
  README.md
  # Dockerfile / compose 在 docker/ 下（仓库约定）
  sycl_infer_ui/
    __init__.py
    __main__.py             # CLI 入口
    app.py                  # FastAPI app factory、lifespan
    config.py               # ui.json / 环境变量 / 命令行、JSONC
    jsonc.py                # 字符串感知的注释剥离（有测试）
    router_client.py        # router HTTP（health/status/models、Bearer）
    control.py              # worker 控制面 JSON-RPC v2 客户端（asyncio）
    snapshot.py             # router + worker + metrics 合并快照
    metrics.py              # 计数器、per-model、请求环、窗口、落盘
    usage.py                # SSE 帧解析、usage/时序提取（纯函数）
    gateway.py              # /v1/* 代理、tee、取消传播
    hooks.py                # hook 加载、匹配、执行、协议校验
    plugin_runner.py        # 子进程/in-process 执行插件，环境构造
    plugin_env.py           # 插件环境：sycl_infer import 根、原生运行时透传
    api.py                  # /ui/api/* 路由
    security.py             # token、CORS/CSP、常量时间比较
    tools/
      __init__.py           # 注册表与工具规格
      registry.py           # 合并 builtin/python/mcp，名字解析
      builtin_curl.py
      builtin_bash.py
      python_tools.py       # 外部 Python 脚本的执行器
      mcp_tools.py          # MCP client manager
    plugin/
      __init__.py           # 给脚本用的标准接口（hook/tool/main）
    web/
      index.html
      vendor.mjs            # esbuild 生成，不入库
      ...                   # 前端资源（见第 6 节）
  tests/
    test_config.py
    test_jsonc.py
    test_metrics.py
    test_usage.py
    test_snapshot.py
    test_control.py
    test_gateway.py
    test_hooks.py
    test_plugin.py
    test_plugin_env.py
    test_python_tools.py
    test_builtin_tools.py
    test_mcp.py
    test_static.py
```

### 5.5 HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | `index.html`（hash 路由，无需 SPA fallback） |
| GET | `/assets/*` | 静态资源（package data 或 `--web-root`），带 ETag、正确 MIME |
| GET | `/health` | `{"status":"ok","router_reachable":true}`，免鉴权 |
| GET | `/ui/api/config` | 浏览器可见配置：模型 id、router URL、控制面是否存在、工具/MCP 概要、版本；**无任何 token** |
| GET | `/ui/api/overview` | 合并快照（5.6） |
| GET | `/ui/api/models` | 模型 + worker 合并列表 |
| GET | `/ui/api/usage?window=300&bucket=10` | 窗口序列、per-model 汇总、命中率 |
| GET | `/ui/api/requests?limit=100&model=&status=` | 最近请求记录 |
| GET | `/ui/api/requests/{id}` | 单条请求 |
| GET | `/ui/api/worker/{id}` | 单 worker 的控制面原始报告 + router 视图 |
| GET | `/ui/api/tools` | 可用工具：`{name, description, parameters, source, server?, approval, enabled}` |
| POST | `/ui/api/tools/exec` | 执行工具：`{name, arguments, conversation_id?, call_id?}` → `{content, is_error, duration_ms, attachments?}` |
| GET | `/ui/api/mcp` | MCP server 状态、工具数、最近错误 |
| GET | `/ui/api/hooks` | 已配置 hook 脚本：事件、模式、匹配、脚本文件（路径/修改时间/大小）、已探测的声明与最近错误 |
| POST | `/ui/api/hooks/refresh` | 重新加载 hook 脚本（body `{name?}`，空表示全部）：`{results: [{name, path, mode, ok, declared: {hooks, tools}, error}], ok}` |
| POST | `/ui/api/metrics/reset` | 清零 UI 账本（不影响 worker） |
| POST | `/ui/api/chat/completions` | 聊天页的 completion 入口（与 `/v1/chat/completions` 共用网关，始终可用） |
| ANY | `/v1/*` | 网关代理；`--no-v1-proxy` 时 404 |
| OPTIONS | `/v1/*` | 204 + 与 router 相同的 CORS |

`/ui/api/*` 统一 `application/json`；错误沿用 OpenAI 形状：
`{"error":{"message":"...","type":"invalid_request_error|server_error"}}`。

### 5.6 聚合快照

`GET /ui/api/overview`：

```json
{
  "generated_at": 1765260000.123,
  "router": {
    "url": "http://127.0.0.1:8080",
    "reachable": true,
    "ready": true,
    "age_s": 0.4,
    "models": {"qwen35-0.8b": "up", "qwen38-27b": "loading"},
    "device_groups": {"gpu.0": {"committed_mb": 4096, "declared_device_mb": 15541}}
  },
  "workers": [
    {
      "id": "qwen35-0.8b",
      "state": "up",
      "pid": 1234,
      "restarts": 0,
      "http": "http://127.0.0.1:18081",
      "backend": "llm",
      "device_group": "gpu.0",
      "remote": false,
      "last_error": "",
      "budget": {"vram_mb": 4096, "kv_cap_mb": 2048, "max_slots": 8},
      "model": {"id": "Qwen3.5-0.8B", "n_ctx": 20480, "n_vocab": 248320, "n_layer": 36},
      "control": {
        "reachable": true,
        "age_s": 0.8,
        "uptime_s": 3612,
        "inflight": 1,
        "rss_bytes": 123456789,
        "devices": [
          {"index": 0, "name": "Intel(R) Arc(TM) A770 Graphics",
           "total_vram_bytes": 17179869184, "free_vram_bytes": 8388608000,
           "used_bytes": 8791325184, "driver_free_vram_bytes": 0, "kv_bytes": 2147483648}
        ],
        "kv": {"used_bytes": 1234, "cap_bytes": 2147483648, "used_blocks": 40,
               "pool_blocks": 64, "pool_cap": 65536},
        "prefix_cache": {"vram_bytes": 536870912, "ram_records": 120, "disk_records": 840}
      }
    }
  ],
  "tools": {
    "counts": {"builtin": 2, "python": 3, "mcp": 7},
    "mcp_servers": {"filesystem": "ready", "docs": "ready"}
  },
  "usage": {
    "scope": "ui_gateway",
    "since": 1765256400.0,
    "lifetime": {"requests": 123, "prompt_tokens": 120000, "completion_tokens": 45000,
                 "cached_tokens": 80000, "cache_hit_rate": 0.667, "errors": 3, "cancelled": 1,
                 "avg_ttft_ms": 210.4, "avg_decode_tps": 42.3, "avg_prefill_tps": 585.0},
    "window": {"seconds": 300, "requests": 12, "prompt_tokens": 9000, "completion_tokens": 3000,
               "cached_tokens": 6000, "cache_hit_rate": 0.667, "errors": 0, "cancelled": 0,
               "avg_ttft_ms": 205.0, "avg_decode_tps": 42.0, "avg_prefill_tps": 590.0},
    "per_model": [
      {"model": "qwen35-0.8b", "requests": 10, "prompt_tokens": 8000,
       "completion_tokens": 2500, "cached_tokens": 5000, "cache_hit_rate": 0.625}
    ]
  }
}
```

| 块 | 来源 | 缺失时 |
|---|---|---|
| `router.*` | `/health` + `/router/status` | `reachable:false`，保留最后成功值并显示 `age_s` |
| `workers[].state/pid/...` | `/router/status` | 空列表 |
| `workers[].model.meta` | `/v1/models` 的 `meta` | 只显示控制面身份 |
| `workers[].control.*` | 控制面 `stats` | `reachable:false`，其余字段省略 |
| `tools.*` | 工具注册表 / MCP manager | 空 |
| `usage.*` | UI 指标账本 | 0 值 + `scope` 说明 |

`overview` 不返回大序列；序列由 `/ui/api/usage` 按窗口现算。

### 5.7 统计口径

| 指标 | 公式 | 说明 |
|---|---|---|
| `requests` | 代理路径上完成的请求数（含错误、取消） | 非 completion 请求不计 token，但计请求 |
| `prompt_tokens` | Σ `usage.prompt_tokens` | 多 choice 时 usage 已求和 |
| `completion_tokens` | Σ `usage.completion_tokens` | |
| `cached_tokens` | Σ `usage.prompt_tokens_details.cached_tokens`（或 `prompt_cache_hit_tokens`） | 前缀缓存复用的 prompt token |
| `cache_hit_rate` | `cached_tokens / prompt_tokens`（分母 0 为 `null`） | **token 加权**，不是请求命中率 |
| `ttft_ms` | 请求发出 → 第一个带 `content`/`reasoning_content`/`tool_calls` 的 delta | 流式才有；非流式 `null` |
| `prefill_tps`（单请求） | `prompt_tokens / (ttft_ms/1000)` | **估算**，含排队/网络；界面标 `≈` |
| `decode_tps`（单请求） | `(completion_tokens - 1) / (t_last - t_first)` | completion < 2 为 `null` |
| `avg_ttft_ms` | Σttft / Σ有 ttft 的请求数 | |
| `avg_prefill_tps` | Σprompt_tokens / Σttft_seconds（仅流式且有 TTFT 的请求） | **token 加权**，不是各请求速度的算术平均；估算，标 `≈` |
| `avg_decode_tps` | Σdecode_tokens / Σdecode_seconds | **token 加权**；无样本时为 `null` |
| `error_rate` | `errors / requests` | 非 2xx、上游失败、解析失败 |
| `cancelled` | 客户端中断导致的 499 类记录 | 不算错误，单独显示 |
| `hook_ms` | 请求 hook 的总耗时 | per-request 记录，也进聚合 |

`avg_prefill_tps` / `avg_decode_tps` 按 Dashboard 选择的时间窗计算；窗口内没有带 TTFT 或可测
decode 的请求时显示 `--`，不显示 0。

`cached_tokens` 是**前缀缓存 token 复用**；worker 卡片上的"前缀缓存记录数/占用字节"是**缓存占用**。
两者在 Dashboard 上都显示，并用 tooltip 区分。

### 5.8 Worker 轮询（Python 控制面客户端）

* `control.py` 用 `asyncio.open_connection` 实现 `src/common/jsonrpc.h` 的 JSON-RPC 2.0 over
  TCP/NDJSON 协议：一行一个 JSON；握手 `hello` 带 `{"protocol":2,"token":"..."}`，之后同一连接
  视为已认证；请求/响应按 id 匹配。
* 首次连接调用 `hello`（模型身份、设备清单），之后每周期 `stats`；断线指数退避（2 s → 30 s）。
* 每模型独立的 `next_due`，慢 worker 不阻塞其它模型；连接 2 s、调用 5 s 超时。
* `control_token_file` 的读取规则与 router 一致（去尾部换行）；token 只在内存，不写日志、
  不进 `/ui/api/config`。
* 报告存入 `dict[str, WorkerView]`；写锁只在替换时持有，不在 RPC 期间持有。
* ONNX worker 没有引擎报告：只显示 router 状态与模型条目，控制面字段标为不可用。
* 协议漂移风险由测试兜底：用固定帧 fixture 回放（与 `docs/design/16-router.md` §5 的帧格式一致）。

### 5.9 网关代理与取消传播

`/v1/*` 只做"转发 + tee"，不做路由、不改写 `model`（router 是路由权威）。

* **请求**：原样转发方法、路径、查询串、body；剥掉逐跳头（`Connection`、`Keep-Alive`、
  `Transfer-Encoding`、`TE`、`Upgrade`），注入 `Authorization: Bearer <router token>`（若配置）。
  body 上限与 router 一致（512 MiB）。
* **响应**：非流式原样透传状态码与 body；流式逐帧透传，不缓冲、不重排。
* **usage 采集**：仅 `/v1/chat/completions`、`/v1/completions`。流式时若客户端没要
  `stream_options.include_usage`，向上游强制加上，解析 usage 帧后**不转发**；客户端要了就转发。
  非流式解析 body 的 `usage`。
* **时序**：记录 t0、首 token、末 token、结束；响应头带 `X-UI-Request-Id`。
* **取消传播**：ASGI 的 `StreamingResponse` 在客户端断开时取消生成器 / 收到
  `http.disconnect`；生成器的 `finally` 关闭 httpx 上游流（`async with client.stream(...)`），
  连接关闭 → router 的 SSE 转发看到断流 → router 中止 worker 请求 → worker 取消生成。
  这是 v1 的 C++ 取消链在 ASGI 下的等价物，必须用真实断连测试（见 9）。
* **不重试**：生成请求非幂等。
* **错误**：上游不可达 → 502；超时 → 504；上游 4xx/5xx 原样透传。

### 5.10 Python 运行时 hook

目标：请求到达 UI 时执行可配置的 Python 脚本，脚本可向请求中注入内容。

#### 5.10.1 配置

见 5.3 的 `hooks.scripts[]`。字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `name` | 必填 | 唯一名字，出现在响应头与日志 |
| `path` | 必填 | Python 脚本路径 |
| `events` | `["before_request"]` | 支持 `before_request`、`after_response` |
| `mode` | `subprocess` | 或 `in_process`（仅信任脚本） |
| `timeout_ms` | 2000 | 子进程模式强制生效（超时 kill 进程组） |
| `on_error` | `continue` | `continue`：记录并跳过；`reject`：请求返回 500 |
| `order` | 100 | 小的先执行 |
| `match` | 空 | 按 `model`、`path` 过滤；空匹配所有 |
| `env` | 空 | 子进程额外环境变量 |
| `cwd` | 继承 | 子进程工作目录 |
| `max_output_bytes` | 1048576 | 脚本输出的上限 |

Hook 只对 `/v1/chat/completions`、`/v1/completions` 默认生效（`match.path` 可扩展，但 body 必须是 JSON）。

#### 5.10.2 标准接口

插件 helper 包 `sycl_infer_ui.plugin`：

```python
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def inject_context(req, ctx):
    req.inject_system(
        f"当前时间：{ctx.now().isoformat()}；用户环境：{ctx.env.get('APP_ENV', 'dev')}"
    )
    req.messages.append(
        {"role": "system", "content": "回答时优先引用注入的资料。"}
    )

if __name__ == "__main__":
    main()
```

`req`（`RequestView`）提供：

* `req.body`：请求的 `dict`（可直接改）；
* `req.messages`：`body["messages"]` 的便捷属性；
* `req.inject_system(text, position="first"|"last")`；
* `req.inject_message(message, index=None)`；
* `req.set(key, value)` / `req.get(key, default)`；
* `req.add_tool(tool_spec)`；
* `req.short_circuit(status, body)`：不转发，直接返回（例如策略拦截）。

`ctx`（`HookContext`）提供：`request_id`、`model`、`path`、`client`（`chat`/`api`）、
`started_at`、`now()`、`env`（只读的安全环境副本）、`log(message)`、
`shared`（跨脚本共享状态，见 5.10.8）。
不提供：router token、控制面 token、文件系统/网络特权（脚本本身当然可以用 Python 标准库，
这是信任模型的一部分）。

#### 5.10.3 子进程线协议（v1）

stdin 一个 JSON：

```json
{
  "protocol": 1,
  "kind": "hook",
  "event": "before_request",
  "script": "inject-context",
  "request": { "...OpenAI 请求体..." },
  "context": {
    "request_id": "ui-000123",
    "path": "/v1/chat/completions",
    "model": "qwen35-0.8b",
    "client": "chat",
    "started_at": "2026-12-09T07:00:00Z"
  }
}
```

stdout 一个 JSON：

```json
{"protocol": 1, "ok": true, "request": { "...修改后的请求体..." }, "notes": ["injected 1 system message"]}
```

或短路：

```json
{"protocol": 1, "ok": true, "short_circuit": {"status": 200, "content_type": "application/json",
 "body": {"choices": []}}}
```

或失败：

```json
{"protocol": 1, "ok": false, "error": "policy denied"}
```

规则：

* `before_request` 改写后的请求体 1 MiB 上限、消息数 512 上限；脚本输出受 `max_output_bytes` 限制。`after_response` 的响应全文不截断。
* 脚本只能改请求体，不能改目标 router 地址、认证头或 UI 的监听配置。
* Hook 按 `order` 链式执行，后一个看到前一个的结果。
* `context.shared` 是跨脚本共享状态的快照，结果里的 `shared` 是本次脚本的变更
  列表（5.10.8）。
* 子进程模式超时 kill 进程组；`in_process` 模式无法强制超时，只适用于可信脚本（在文档与
  `/ui/api/hooks` 中标注）。
* stderr 被捕获到日志（截断），不回给模型。
* 每次请求记录 `hook_ms` 与参与 hook 的名字；响应头 `X-UI-Hooks: inject-context=12ms`。

#### 5.10.4 `after_response`

在响应完整发送后作为后台任务执行，流式与非流式响应都会触发。`response` 是本次响应的
全文，不截断：

| 字段 | 说明 |
|---|---|
| `status` | 上游 HTTP 状态（客户端中途断开记 499） |
| `usage` | usage 对象（`prompt` / `completion` / `cached` / `reasoning`） |
| `finish_reason` | OpenAI 的结束原因（`stop`、`length`、`tool_calls` 等） |
| `text` | choice 0 按生成顺序拼接的全部文本（思考 + 正文） |
| `content` | choice 0 的最终答案正文 |
| `reasoning` | choice 0 的思考过程（`reasoning_content` / `reasoning`） |
| `tool_calls` | choice 0 聚合后的工具调用列表（流式分片按 `index` 合并） |
| `message` | choice 0 组装好的 assistant 消息：`role`、`content`、可选 `reasoning_content` 与 `tool_calls` |
| `choices` | 每个 choice 一条：`index`、`finish_reason`、`text`、`message`（`n > 1` 时不会被合并） |
| `timings` | 时序（TTFT、decode/prefill tok/s、总耗时等；非流式只有 `duration_ms`） |

它的返回值只用于记录 `notes`，不能修改已发出的响应。它不阻塞流。

#### 5.10.5 使用项目的 Python 绑定

Hook 与 Python 工具脚本可以直接使用本项目的 Python 绑定（`python/sycl_infer`），
不需要脚本自己打包或编译依赖：

```python
import sycl_infer as si
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def classify(req, ctx):
    with si.Model(ctx.env.get("CLASSIFIER_GGUF", "/models/tiny.gguf"), device="cpu") as m:
        label = m.generate(req.messages[-1]["content"], max_tokens=8).text
    req.inject_system(f"input class: {label}")

if __name__ == "__main__":
    main()
```

定位规则：

* import 根：UI 解释器里已安装的 `sycl_infer`（wheel 或操作者的 PYTHONPATH），
  否则是源码 checkout 的 `python/` 目录；`plugin.python_path` 里的路径排在自动定位之前。
* 原生库：由绑定自己解析（wheel 的 `_lib`，或开发构建的 `SYCL_INFER_LIB`）。
  UI 把 `SYCL_INFER_LIB` 与 `LD_LIBRARY_PATH` 透传给子进程（都不是凭据）；
  其余变量用 `plugin.env` / 脚本自己的 `env`。
* 子进程里 `import sycl_infer` 总是可用；真正创建 `Model` 还要求原生库与驱动就绪，
  缺库时绑定抛出带提示的 `ImportError`。要复用 worker 已加载的模型（而不是再加载
  一份），用下一节的 C API 面。
* `in_process` 模式在 UI 进程内执行：这里加载的模型/上下文直到 UI 退出才会释放，
  只应给可信脚本。

#### 5.10.6 在 hook 里调用 worker 的 C API

hook 与模型不在同一进程。worker 可以开一个 **C API 面**（`--capi-port`），把
Python 绑定能调用的 C API 全部开放给它已经加载的模型（生成/对话、tokenize、
info/stats、research 探针），hook 用 `sycl_infer_ui.plugin.capi` 调用，不必再
加载一份模型：

```python
from sycl_infer_ui.plugin import hook, main, capi

@hook("before_request")
def probe(req, ctx):
    w = capi.client(ctx)
    label = w.chat([{"role": "user", "content": "classify: " + req.messages[-1]["content"]}],
                   options={"max_tokens": 8, "temperature": 0}).text
    act = w.capture_ffn(["苹果", "梨"], layer=-1)
    sim = w.similarity(w.pattern(act))
    req.inject_system(f"class={label} sim={sim[0][1]:.2f}")

if __name__ == "__main__":
    main()
```

* 端点来源：`ctx.capi`。优先取 router 配置里该模型 worker 的 `capi` /
  `capi_token(_file)`；没有 router 配置时用 `ui.json` 的 `capi.url` /
  `capi.token_file`。
* C API 面是独立监听、独立令牌、独立协议版本，与控制面互不相通；hook 只会拿到
  这个面的令牌，永远拿不到 router/控制面的令牌。
* 生成请求走 worker 的连续批处理，和 HTTP 请求同一条路径；`stream: true` 时逐
  token 返回（客户端用 `on_token` 回调），连接断开则取消。
* 采集（capture）会重置引擎的 per-slot 状态，所以它会先让 scheduler 静默：
  停止准入、等在途请求结束，再采集、再恢复。`wait_ms`（默认 5 s）是等待上限；
  `wait_ms: 0` 只在 worker 空闲时采集，否则报错。
* 张量是 base64 float32，不需要 numpy；协议与方法表见
  [09-server.md §9](09-server.md)。

#### 5.10.7 信任模型

Hook 是操作者安装的任意 Python 代码，默认子进程模式可以超时终止，但**不是安全沙箱**。
只有可信脚本才应配置；不可信代码应放进单独的容器/用户。UI 不会自动安装或发现 hook，
只在配置里显式列出。

#### 5.10.8 跨脚本共享状态

同一 UI 进程内运行的 hook 脚本共享一份内存状态：`before_request` 写入的数据，
同一请求的 `after_response`（或链上的下一个 hook）能读到。典型用途是按
`ctx.request_id` 关联同一请求的前后阶段、跨请求计数器或小缓存。

```python
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def remember(req, ctx):
    ctx.shared["req:" + ctx.request_id] = {"model": ctx.model, "seen": True}

@hook("after_response")
def report(resp, ctx):
    entry = ctx.shared.pop("req:" + ctx.request_id, None)
    ctx.log(f"finished: {entry}")

if __name__ == "__main__":
    main()
```

* `ctx.shared` 是本次调用开始时的**快照**，按字典使用：
  `ctx.shared[k] = v`、`ctx.shared.update({...})`、`del ctx.shared[k]`、
  `ctx.shared.pop(k, default)`、`ctx.shared.setdefault`、`ctx.shared.clear()`、
  `k in ctx.shared`、`len()`、`.keys()/.items()/.values()`。
* 脚本正常退出后，UI 进程按记录顺序原子地应用它的修改。脚本抛异常则不提交任何
  修改；同一个 hook 里 `set` 后 `delete` 同一 key，以后一个操作为准。
* `in_process` 与 `subprocess` 行为一致：脚本拿到的始终是快照，永远看不到其他
  脚本的中间状态。多个 `after_response` hook 按配置顺序执行，后一个看到前一个
  已提交的结果；不同请求之间以最后提交者为准（同一 key 后写覆盖先写）。
* 键空间是全局的，脚本自行管理命名（例如用 `ctx.request_id` 或脚本名前缀）。
* 线协议：`context.shared` 是快照对象；stdout 结果可带
  `"shared": [{"op": "set", "key": "k", "value": 1}, {"op": "delete", "key": "k"},
  {"op": "clear"}]`（见 5.10.3 的 v1 规则）。
* 上限 1 MiB（每次 hook 调用都会携带一份快照）。超限或非法的修改视为该 hook
  失败，由 `on_error` 决定 `continue` 还是 `reject`。
* 只在 UI 进程内存中保存：不落盘、不写日志，进程退出即丢弃。UI 重启后状态为空。

#### 5.10.9 列出与刷新 hook 脚本

`GET /ui/api/hooks` 列出每个已配置脚本，`POST /ui/api/hooks/refresh`（或 Web UI
“Hooks”卡片里的每行“刷新”/“刷新全部”按钮）让磁盘上的修改立即生效，不必重启 UI：

* `subprocess` 模式本来就每次调用都重新执行文件，编辑已经生效；刷新只做一次
  `describe` 探测，用来校验新文件并报告它声明的 `hooks`/`tools`。
* `in_process` 模式缓存已加载的模块，装饰器也只注册一次。刷新会丢弃该脚本的模块
  缓存与字节码缓存、清空它的注册表条目，再重新执行并探测；因此同一个事件不会被
  注册成两份（否则每个请求会跑两次 hook）。
* 刷新失败（语法错误、文件不存在、探测超时）只报告错误：旧的模块与注册表条目被
  恢复，正在服务的 hook 继续按旧代码工作。错误显示在该行并在 `last_error` 中保留，
  直到下一次成功刷新。
* 只重载 hook 脚本文件本身；脚本导入的辅助模块仍在 `sys.modules` 中，需要重启才能
  更新（与 Python 的模块缓存一致）。
* 跨脚本共享状态（5.10.8）不因刷新而清空。

### 5.11 工具子系统

#### 5.11.1 注册表与执行流

统一工具规格（与 OpenAI function 参数同构）：

```json
{
  "name": "curl",
  "description": "Fetch a web page or HTTP API.",
  "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
  "source": "builtin",
  "server": null,
  "approval": "ask",
  "enabled": true
}
```

执行流：

1. 浏览器从 `GET /ui/api/tools` 读取可用工具，用户在会话里勾选。
2. 聊天请求的 `tools` 数组由浏览器组装（标准 OpenAI 形状）。
3. 模型流式返回 `tool_calls`；浏览器按 `index` 聚合。
4. 浏览器显示工具卡；按配置的 `approval` 决定是直接运行还是等用户点击"运行"。
5. 浏览器调用 `POST /ui/api/tools/exec`：

   ```json
   {"name": "curl", "arguments": {"url": "https://example.com"},
    "conversation_id": "c-123", "call_id": "call_abc"}
   ```

   后端按名字解析到 builtin / Python 插件 / MCP server 并执行。
6. 后端返回：

   ```json
   {"content": "...", "is_error": false, "duration_ms": 123,
    "attachments": [{"mime": "image/png", "name": "chart.png", "data_base64": "..."}]}
   ```

7. 浏览器把 `content` 作为 `role:"tool"`、`tool_call_id` 追加，并（可选自动）继续请求。

**审批的边界**：`/ui/api/tools/exec` 是本地特权接口；`approval: "ask"` 是 UI 交互约定，
不是密码学证明。真正的安全边界是 UI 的网络暴露面与操作者信任（见 5.13）。
`approval: "deny"` 的工具后端会拒绝执行。

外部 API 客户端（直接打 `/v1`）不会触发服务端工具执行：它们照常收到 `tool_calls`，
自己执行。这保持了 OpenAI 语义，也避免代理替陌生人跑 bash。

#### 5.11.2 内置 `curl`

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `url` | 必填 | 仅 `http`/`https` |
| `method` | `GET` | GET/POST/PUT/PATCH/DELETE/HEAD |
| `headers` | `{}` | 不允许覆盖 `Host`；`Authorization` 允许（调用者自担） |
| `body` | `null` | 字符串 |
| `format` | `text` | `text`（去 HTML 标签）/`html`/`json` |
| `max_bytes` | 1048576 | 上限 4 MiB |
| `timeout_s` | 20 | 上限 60 |
| `follow_redirects` | true | 最多 5 跳，每跳重新做地址检查 |

SSRF 防护（与 `src/server/url_fetch.cpp` 同一策略）：解析主机名，任一地址非公网就拒绝
（loopback、私网、link-local、CGNAT、multicast、reserved、IPv6 对应段），
重定向逐跳复检；`allow_private: true` 才放行内网（默认 false）。
返回 `{status, content_type, final_url, truncated, body}` 的文本形式。
不使用 shell，也不调用系统 `curl`；`bash` 工具才提供真正的命令行自由度。

#### 5.11.3 内置 `bash`

参数：`{command, cwd?, timeout_s?}`；执行 `bash -lc <command>`。

* **默认关闭**（`tools.builtin.bash.enabled=false`），开启后默认 `approval: "ask"`。
* `workdir` 必须在配置的根目录内（默认 `/workspace`）；`cwd` 不能逃出根目录。
* 超时默认 30 s、上限 300 s；超时 kill 整个进程组。
* 输出上限 256 KiB/流；超出截断并附 `[truncated]`。
* 环境变量：**黑白名单**。只继承 `PATH`、`HOME`、`LANG`、`TERM` 等安全变量；
  `SYCL_INFER_ROUTER_TOKEN*`、控制面 token、MCP header、UI token 等显式剔除。
* 返回文本：

  ```text
  exit_code: 0
  --- stdout ---
  ...
  --- stderr ---
  ...
  ```

* **不是沙箱**：它以 UI 进程的用户权限执行。Docker 部署应使用非 root、只挂载 `/workspace`、
  不放 docker socket、不挂 secret；`approval: "ask"` 是默认防线。
* 可选 `allowed_commands` / `deny_patterns` 正则（配置错误即启动失败），用于只读部署。

#### 5.11.4 外部 Python 工具

配置见 5.3 的 `tools.python[]`。一个脚本可声明多个工具，标准接口与 hook 共用 helper：

```python
from sycl_infer_ui.plugin import tool, main

@tool(
    name="word_count",
    description="Count the words in a text",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)
def word_count(args, ctx):
    return {"content": str(len(args["text"].split()))}

if __name__ == "__main__":
    main()
```

* **发现**：启动时以 `{"protocol":1,"kind":"describe"}` 调用脚本，返回
  `{"protocol":1,"tools":[{name, description, parameters}]}`；`in_process` 模式直接导入并调用
  `describe()`。
* **执行**：`{"protocol":1,"kind":"tool","name":"word_count","arguments":{...},"context":{...}}`
  → `{"protocol":1,"ok":true,"content":"...","is_error":false,"structured":{...}}`。
* 工具名全局唯一（与 builtin/MCP 冲突是配置错误）。
* 超时、输出上限、stderr 捕获、环境变量规则与 hook 相同。
* 结果为文本发给模型；图片等附件通过 `attachments` 返回给浏览器展示，模型只收到文本占位
  （OpenAI 的 tool 消息内容只有字符串）。

#### 5.11.5 MCP

* 使用官方 `mcp` Python SDK（2.x）的 stdio 与 streamable HTTP 客户端；每个 server 一个会话。
* 启动时连接、`initialize`、`tools/list`；缓存工具规格；server 支持
  `tools/list_changed` 时刷新。
* 工具命名：`mcp__<server>__<tool>`，各段清洗为 `[A-Za-z0-9_-]`，总长 ≤64；
  冲突加数字后缀并保留双向映射。原始名字在工具详情里显示。
* 调用：模型工具名 → 映射 → 对应 server 的 `tools/call`。
* 结果转换：
  * 文本 content 拼接；
  * 图片/音频等非文本 content 存入 `attachments`，模型收到 `[image omitted: image/png, N bytes]`
    之类的占位；
  * `structuredContent` 序列化为 JSON 文本；
  * `isError` → `is_error: true`。
* 生命周期：启动时连接；崩溃后指数退避重连；状态（`ready/degraded/down`）显示在 UI；
  退出时关闭会话与子进程。
* 安全：MCP server 是操作者配置的代码/远程端点；stdio 以 UI 用户权限运行；远程要有 TLS 与
  header。工具描述是**不可信文本**（可能含 prompt injection），审批策略是动作层面的防线。
* v1 不实现 MCP resources/prompts/sampling/elicitation；协议里保留扩展点。

### 5.12 异步模型与生命周期

* Uvicorn 事件循环处理 HTTP/SSE；httpx AsyncClient 连接池访问 router；`asyncio` 子进程跑 hook 和 Python 工具。
* 后台任务：router/worker 轮询、MCP 会话、指标定时落盘；`lifespan` 启动/关闭。
* 指标：事件循环内单写者；若从线程回调更新，用 `asyncio.Lock` 或 `loop.call_soon_threadsafe`。
* 关闭：停止接收新请求 → uvicorn graceful shutdown → 关闭 MCP 会话/子进程 → 指标落盘。
  子进程统一 `terminate()` → 超时 `kill()` 进程组。
* 并发上限：hook 子进程、Python 工具子进程各有一个信号量（默认 4），防止一次会话打爆进程数。

### 5.13 安全模型

信任层级：

| 对象 | 信任度 | 说明 |
|---|---|---|
| UI 操作者 | 可信 | 能配置 hook、工具、MCP、bash |
| 模型输出 | 不可信 | 可请求工具、可被网页内容注入 |
| MCP server / Python 工具 | 半可信 | 操作者安装，但可能被攻破或本身有恶意 |
| 网页内容 / 工具结果 | 不可信 | prompt injection 的常见载体 |

控制：

* 默认 loopback；非 loopback 建议 UI token + 反向代理。
* `bash` 默认关闭；`curl`/`bash`/MCP 的 `approval` 默认 `ask`；`deny` 可在后端强制拒绝。
* `curl` 走 SSRF 策略；不允许 `file://` 等协议；重定向逐跳复检。
* 子进程环境白名单，绝不把 router/control/MCP 令牌传给 `bash` 或 Python 工具。
* 输出、消息体、hook 输入输出都有大小上限；超时必 kill。
* 前端 Markdown 经 DOMPurify；CSP 禁止内联脚本/style。
* 日志不记录 Authorization、请求体、工具参数中的敏感值（工具参数默认只记名字与大小）。
* **不承诺沙箱**：hook、Python 工具、bash 都是任意代码执行；边界是 OS 用户/容器。

### 5.14 降级行为

| 情形 | 表现 |
|---|---|
| router 不可达 | banner "router 不可达，显示最后快照"；模型列表用最后成功值；聊天 502 |
| 控制面不可达 | worker 行显示 router 状态 + "控制面不可用"；无显存/KV 块 |
| 未给 router 配置 | 不轮询 worker；提示"未提供 router 配置，worker 详情不可用" |
| 模型 `down/loading` | 模型选择器显示徽标；请求由 router 返回 503 |
| ONNX worker | 只显示状态、地址、backend |
| MCP server down | 工具从选择器消失/标灰；卡片显示 server 错误；其它工具不受影响 |
| hook 超时/失败 | `on_error` 决定继续或 500；响应头与日志记录原因 |
| 工具超时/失败 | 工具结果 `is_error:true`；对话可继续 |
| 指标为空 | 0 值 + 统计口径说明，不显示伪造曲线 |

---

## 6. 前端设计

### 6.1 技术栈与结构

* 原生 ES modules、CSS 变量、无框架。
* `marked` + `DOMPurify` 是仅有的前端依赖，由 `package.json`/npm 管理；
  `npm run build` 用 esbuild 生成 `web/vendor.mjs`（不入库），运行时不访问 CDN。
* Hash 路由：`#/dashboard`、`#/models`、`#/chat/:conversationId?`、`#/settings`。
* 视图生命周期 `mount(el)` / `unmount()`；DOM 用 `lib/dom.js` 的 `h()` 构建，不拼 `innerHTML`
  （Markdown 除外，且必须清洗）。

```text
web/
  index.html
  app.js                 # 壳、路由、主题、全局状态
  api.js                 # fetch 封装、错误规范、鉴权头
  store.js               # 极简订阅式状态
  router.js              # hash 路由
  i18n.js                # zh-CN / en-US
  lib/sse.js             # 增量 SSE 解析
  lib/markdown.js        # marked + DOMPurify + 链接/图片策略
  lib/charts.js          # SVG 折线/柱状/sparkline
  lib/db.js              # IndexedDB 封装与迁移
  lib/stats.js           # token/速度/命中率计算
  components/*.js
  views/dashboard.js
  views/models.js
  views/chat.js
  views/settings.js
  styles/{tokens,base,layout,dashboard,chat}.css
```

### 6.2 信息架构

左侧导航：`概况 / 模型 / 聊天 / 设置`；顶部全局栏显示 router 状态点、"统计范围"标签、主题切换。
移动端底部标签栏。桌面聊天三栏；≤1280 检查器变抽屉；≤900 会话列表变抽屉。

### 6.3 页面一：服务概况

```text
┌ 概况 ──────────────────────────────────────────────── [router: up] [5 分钟 ▾] [刷新] ┐
│ ┌请求数────┐ ┌输入 token─┐ ┌输出 token─┐ ┌缓存 token─┐ ┌缓存命中率─┐ ┌错误──┐       │
│ │ 1,234    │ │ 1.20 M     │ │ 345 k      │ │ 800 k      │ │ 66.7 %     │ │ 3    │       │
│ │ ▁▂▃▅▆█   │ │ ▁▂▃▅▆█     │ │ ...        │ │ ...        │ │ ...        │ │ ...  │       │
│ └──────────┘ └────────────┘ └────────────┘ └────────────┘ └────────────┘ └──────┘       │
│ ┌平均 prefill──┐ ┌平均 decode──┐ ┌TTFT 平均────┐ ┌并发──────────┐                    │
│ │ ≈ 585 tok/s   │ │ 42.3 tok/s    │ │ 0.21 s       │ │ 3            │                    │
│ └───────────────┘ └───────────────┘ └──────────────┘ └──────────────┘                    │
│ ┌吞吐（最近 5 分钟）──────────────────────────────┐ ┌延迟──────────────────────────┐  │
│ │  prompt/completion tok/s 折线                    │ │ TTFT p50/avg、平均 prefill ≈  │  │
│ │                                                  │ │ 平均 decode tok/s            │  │
│ └──────────────────────────────────────────────────┘ └──────────────────────────────┘  │
│ ┌Workers ─────────────────────────────────────────────────────────────────────────────┐ │
│ │ 模型 | 状态 | 设备 | 显存 used/total | KV used/cap | 前缀缓存 | 并发 | uptime | 重启 │ │
│ └─────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌设备组预算────────────────────────────┐ ┌最近请求───────────────────────────────────┐ │
│ │ gpu.0 committed 4096 / 15541 MiB      │ │ 时间 | 模型 | 状态 | in/out/cache | TTFT | │ │
│ │ gpu.0,gpu.1 ...                      │ │ decode | 耗时 | hook                       │ │
│ └──────────────────────────────────────┘ └───────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

* 时间窗：1 分钟 / 5 分钟 / 15 分钟 / 1 小时 / 本次运行；只影响 usage，worker/router 始终当前值。
* 统计口径徽标：`经 UI` / `全部请求`，悬停说明。
* 每个数字带来源 tooltip：usage / 控制面 / UI 账本。
* 状态徽标：`up / loading / starting / degraded / restarting / failed / stopping`，颜色 + 文本。
* `age_s` 超过 3 个轮询周期显示"数据已陈旧"。
* 点击模型行 → 模型详情；点击请求行 → 请求详情（原始 usage、TTFT、hook 耗时、错误）。
* 1 Hz 刷新；页面隐藏时暂停。

统计卡片与来源：

| 卡片 | 字段 | 来源 |
|---|---|---|
| 请求数 | `usage.*.requests`、当前并发 `inflight` | UI 账本 + 控制面 |
| 输入 token | `prompt_tokens` | usage |
| 输出 token | `completion_tokens` | usage |
| 缓存 token | `cached_tokens` | usage |
| 缓存命中率 | `cached/prompt` | usage |
| 错误 | `errors`、`error_rate` | UI 账本 |
| **平均 prefill 速度** | `avg_prefill_tps`（≈） | UI 账本时序；仅流式请求 |
| **平均 decode 速度** | `avg_decode_tps` | UI 账本时序；token 加权 |
| TTFT 平均 | `avg_ttft_ms` | UI 账本时序 |
| 并发 | 控制面 `inflight` 之和 | 控制面 |

* 两张速度卡片跟随顶部时间窗选择（默认最近 5 分钟），悬停显示窗口与样本数；
  窗口内无样本时显示 `--`。
* 平均 prefill 是 `Σprompt_tokens / ΣTTFT`，含排队与网络，标 `≈`；平均 decode 是
  `Σdecode_tokens / Σdecode_seconds`，两者都不是各请求速度的算术平均。

### 6.4 页面二：模型、Worker 与工具

模型表列：模型 id（+ 内部 advertised id）、worker 地址/pid/remote、状态/重启/最后错误、
设备组与卡数、显存预算与实测、KV、前缀缓存、`n_ctx/n_vocab/n_layer`、pipeline。
操作：复制 id/地址、详情抽屉、"在聊天中使用"。没有启动/停止按钮。

页面下方是**工具与 MCP 面板**（只读，配置在 `ui.json`）：

* MCP server 列表：名称、transport、状态（ready/degraded/down）、工具数、最近错误、重连次数。
* Python 工具脚本：路径、声明的工具、模式（subprocess/in_process）、最近一次错误。
* 内置工具：`curl`、`bash` 的启用/审批状态。
* Hook 列表：名称、事件、模式、最近一次耗时/错误。

### 6.5 页面三：聊天

#### 6.5.1 布局

```text
┌ 会话 ───────────┬ 对话 ──────────────────────────────────────────────┬ 参数/工具 ─────┐
│ [+ 新建] [搜索] │ [模型 ▾ ● up] [思考 ▾] [参数]      [上下文 12k/131k] │ 模型            │
│ ▸ 今天          │                                                    │ temperature 0.7 │
│   · 会话 A   ⋯  │   你：…… [图片缩略图]                               │ top_p 0.8       │
│   · 会话 B      │   助手：                                            │ max_tokens      │
│ ▸ 昨天          │   ▸ 思考了 3.2 s（可展开）                           │ …               │
│   · 会话 C      │   Markdown 正文……                                   │ 工具            │
│                 │   ┌ 工具调用：mcp__docs__search ───────────────┐     │ ☑ curl          │
│                 │   │ {"q":"..."} [运行] [拒绝] [编辑参数]        │     │ ☑ mcp__docs__* │
│                 │   │ 状态：待审批 · 来源：MCP docs              │     │ ☐ bash          │
│                 │   └────────────────────────────────────────────┘     │ [编辑 JSON]     │
│                 │   TTFT 0.21 s · prefill ≈585 tok/s · decode 42.3 …  │                 │
│                 ├────────────────────────────────────────────────────┤                 │
│                 │ [图片] [文件] [工具] [思考]  输入……        [停止]  │                 │
└─────────────────┴────────────────────────────────────────────────────┴─────────────────┘
```

#### 6.5.2 会话管理

新建、重命名、删除（确认）、置顶、搜索（标题 + 消息）、复制、导出/导入。
按更新时间分组；显示最后模型与消息数。会话与附件存 IndexedDB（6.7），设置存 `localStorage`。
导出 `sycl-infer-chat/v1` JSON（附件可选内联）与纯 Markdown。删除前先停止生成。

#### 6.5.3 消息与流式

* 用户消息：文本 + 媒体附件，可编辑（提示后续回复会被删除）。
* 助手消息：思考块、正文、工具卡、错误卡、统计脚注、hook 标记。
* 状态机：`idle → sending → waiting_headers → streaming_reasoning → streaming_content →
  tool_calls → awaiting_tool → done | stopped | error`。
* 增量用 `requestAnimationFrame` 合并；Markdown 渲染节流（≥100 ms 或每 200 token）。
* 自动滚动只在底部；否则显示"跳到最新"。
* 停止：AbortController；保留已生成内容并标记 `stopped`。
* 重试/重新生成：从该助手消息处截断重发；分支保留在消息树（`parentId`）。
* 错误：内联卡片（HTTP 状态、`error.message`、可重试），提供"重试"。

#### 6.5.4 思考过程

* `delta.reasoning_content` 聚合到可折叠块；流式中展开，结束后折叠为 `思考了 N.N s`。
* 请求侧 `enable_thinking` / `reasoning_effort` 开关；未设置时显示"使用模型模板默认"。
* 思考文本与正文分开渲染。

#### 6.5.5 工具调用

* 按 `tool_calls[].index` 聚合 `id/name/arguments`；arguments 是字符串片段，结束时尝试 JSON 解析。
* 卡片状态：`pending_approval / running / ok / error / denied / skipped`。
* 卡片显示：工具名、来源徽标（`内置` / `Python: my-tools` / `MCP: docs`）、参数（可编辑）、
  结果（可折叠、可复制、截断提示）、耗时、附件缩略图。
* 审批：`approval: "ask"` 时按钮为 `运行 / 拒绝 / 编辑参数`；`auto` 时按设置自动运行；
  `deny` 时只能拒绝。
* 运行由浏览器调用 `/ui/api/tools/exec`；内置工具、Python 工具、MCP 工具都在服务端执行。
* 结果作为 `role:"tool"` 消息追加；默认询问是否继续，可勾选"自动继续"。
* 外部 API 客户端不经过这个循环。

#### 6.5.6 图文/音视频

* 图片：粘贴、拖拽、文件选择；预览、删除、大小显示。
* 发送形状（与 `request.cpp` 一致）：
  * `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`
  * `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,..."}}`
  * `{"type":"input_audio","input_audio":{"data":"<base64>","format":"wav"}}`
* 前端先检查大小（建议单文件 20 MiB、单请求 48 MiB，低于 worker 的 64 MiB）。
* 模型是否支持多模态在 `/v1/models` 没有声明：附件始终可选，服务端错误原样显示。
* 重发历史时提供"只保留最近 N 张图片"（默认 4）。

#### 6.5.7 统计脚注

```text
TTFT 0.21 s · prefill ≈ 585 tok/s · decode 42.3 tok/s · 123 → 45 tok · 缓存 100 (81%) · stop
```

* `prefill` 带 `≈` 与 tooltip："prompt_tokens / 首 token 延迟，含排队与网络，不是引擎内部 prefill 时间"。
* 多模态的 TTFT 还含视觉/音频编码。
* 非流式：`总耗时 1.3 s · 端到端 42.3 tok/s`，不显示 TTFT/prefill。
* 流式中实时：`生成中 · 45 tok · 42.3 tok/s · 1.3 s`。
* `finish_reason`：`stop / length / tool_calls / stopped / error`。
* 若请求经过 hook：消息头显示 `已注入上下文 · 12 ms`（来自 `X-UI-Hooks` 响应头）。

上下文仪表：`n_ctx` 来自模型 `meta`；已用量取最近一次响应的 `prompt+completion`，标 `≈`。

#### 6.5.8 参数面板

| 分组 | 字段 |
|---|---|
| 模型 | 模型选择（含 worker 状态徽标） |
| 采样 | temperature、top_p、top_k、min_p、max_tokens、repeat_penalty、repeat_last_n、presence_penalty、frequency_penalty、seed、stop |
| 模式 | `enable_thinking`、`reasoning_effort`、`response_format`（text/json_object/json_schema） |
| 工具 | 勾选可用工具（按来源分组），编辑本次请求的工具集 |
| 高级 | 原始 JSON 覆盖（`logit_bias`、`tool_choice`、`chat_template_kwargs` 等） |

未填字段不发送，由服务端按模型 profile 的 thinking/instruct 预设补齐。提供"重置为未设置"。

### 6.6 设置页

* 外观：主题、语言、字号。
* 聊天默认：默认模型、默认参数、是否默认流式、发送键、自动滚动、自动运行工具、
  自动继续工具循环、历史图片保留数。
* 数据：导出全部会话、导入、清空、存储占用。
* 连接（只读）：router URL、控制面是否可用、MCP server 状态、UI 版本/构建时间。
* 安全：若服务端要求 UI token，输入一次并存 `sessionStorage`。

### 6.7 客户端数据模型（IndexedDB）

数据库 `sycl-infer-ui` 版本 1：

```text
conversations  keyPath id, index updatedAt
  {id, title, createdAt, updatedAt, pinned, model, params, systemPrompt, tools[], lastUsage}
messages       keyPath id, index conversationId, index parentId
  {id, conversationId, parentId, role, parts[], model, createdAt,
   usage?, timings?, finishReason?, error?, hookTrace?}
  parts: {type:"text", text}
       | {type:"reasoning", text, ms?}
       | {type:"image"|"audio"|"video", attachmentId, mime, name, size}
       | {type:"tool_call", index, id, name, arguments, status, source, server?, result?, error?}
       | {type:"tool_result", toolCallId, content}
attachments    keyPath id
  {id, mime, name, size, blob}
kv             keyPath key
```

* `parentId` 支持分支；兄弟消息用 `‹ 2/3 ›` 切换。
* 迁移：`db.version` + 显式升级函数；导出带 schema 版本。
* 配额：QuotaExceeded 时提示清理/导出，不静默丢消息。

### 6.8 流式解析与状态

浏览器 SSE 解析器（`lib/sse.js`）是增量状态机：

* 字节缓冲，按空行切帧，支持 `\n\n` 与 `\r\n\r\n`；
* 每帧取 `data:` 行（忽略注释与 `event:`），`[DONE]` 结束；
* JSON 解析失败保留原文诊断，不崩溃；
* 分发：`delta.content`、`delta.reasoning_content`、`delta.tool_calls[]`、`usage`、
  `finish_reason`、`error`；
* 与后端 `usage.py` 的规则一致（两边各有测试）。

### 6.9 视觉、响应式与无障碍

* 设计令牌：中性浅色底 + 单一强调色；状态色仅用于状态；等宽字体用于数字/代码；4 px 网格。
* 默认浅色（白底），可在顶栏或设置页切换深色并持久化到 `localStorage`；
  `prefers-reduced-motion` 关闭动画。
* 断点：≥1280 三栏；900–1280 检查器抽屉；<900 单栏 + 抽屉 + 底部导航。
* 无障碍：landmark、表格 caption、焦点环、对话框焦点陷阱、
  `aria-live="polite"` 只播报完成/错误（不逐 token）、颜色不是唯一状态信号、AA 对比度、
  触控目标 ≥44 px。
* 空/加载/错误三态都有设计；不用转圈代替一切。

### 6.10 快捷键

| 快捷键 | 动作 |
|---|---|
| `Enter` | 发送（可配置） |
| `Shift+Enter` | 换行 |
| `Esc` | 停止生成 / 关闭抽屉 |
| `Ctrl/Cmd+K` | 命令面板 |
| `Ctrl/Cmd+Shift+O` | 新建会话 |
| `Alt+↑ / Alt+↓` | 上一个 / 下一个会话 |
| `Ctrl/Cmd+Shift+C` | 复制最后一条回答 |

---

## 7. 接口字段支持矩阵（聊天 v1）

| 字段 | UI v1 | 后端行为 |
|---|---|---|
| `model` | 是 | router 路由 |
| `messages`（文本/图片/视频/音频） | 是 | 见 6.5.6 |
| `stream` | 是（默认） | SSE |
| `stream_options.include_usage` | 是 | 聊天始终请求，用于脚注 |
| `temperature/top_p/top_k/min_p` | 是 | 直传 |
| `max_tokens` | 是 | 直传 |
| `stop` | 是（多行 → 数组） | 直传 |
| `seed` | 是 | 直传 |
| `repeat_penalty/repeat_last_n/presence_penalty/frequency_penalty` | 是 | 直传 |
| `enable_thinking/reasoning_effort` | 是 | 直传 |
| `tools/tool_choice` | 是 | 直传；执行循环在 UI + `/ui/api/tools/exec` |
| `response_format`（text/json_object/json_schema） | 是 | 直传 |
| `logit_bias`、`chat_template_kwargs` | 高级 JSON | 直传 |
| `logprobs/top_logprobs` | 否（v1） | 后续可加 |
| `n` | 固定 1 | 多 choice 的 UI 不是 v1 目标 |
| `ignore_eos/best_of/echo/suffix` | 否 | completions 专用，不在聊天页 |

非 OpenAI 头的约定：

| 头 | 方向 | 用途 |
|---|---|---|
| `X-UI-Client: chat` | 浏览器 → 网关 | 标记来源（记录后剥离，不转发） |
| `X-UI-Request-Id` | 网关 → 浏览器 | 请求记录 id |
| `X-UI-Hooks` | 网关 → 浏览器 | `name=12ms,...` 摘要 |

---

## 8. 打包、部署与 Docker

### 8.1 Python 包

* `src/ui/pyproject.toml` 定义 `sycl-infer-ui`；前端资源作为 package data 打进 wheel。
* `python -m sycl_infer_ui` 或 console script 启动。
* 不参与 C++ 的 CMake 构建；`SI_ROUTER_ONLY` 等 CMake 选项与它无关。
* 版本与仓库其它 Python 包独立（`src/ui` 自己的 `0.1.0`）。

### 8.2 Dockerfile（`docker/Dockerfile.ui`）

构建上下文是仓库根目录（与其它镜像一致）：

```dockerfile
FROM node:24-alpine AS web
WORKDIR /web
COPY src/ui/package.json src/ui/package-lock.json ./
RUN npm ci
COPY src/ui/sycl_infer_ui/web ./sycl_infer_ui/web
RUN npm run build

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SYCL_INFER_UI_LISTEN=0.0.0.0:9090

WORKDIR /app

COPY src/ui/pyproject.toml src/ui/README.md ./
COPY src/ui/sycl_infer_ui ./sycl_infer_ui
COPY --from=web /web/sycl_infer_ui/web/vendor.mjs ./sycl_infer_ui/web/vendor.mjs
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 ui
USER ui

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9090/health')" || exit 1

ENTRYPOINT ["python", "-m", "sycl_infer_ui"]
```

* 运行时是纯 Python，不需要 oneAPI/SYCL/oneDNN；只有 web 构建阶段需要 Node。
* 非 root；`/workspace` 由 compose 挂载给 bash 工具（若启用）。
* 生产构建可以用带哈希的 lock 文件加固；当前 Dockerfile 直接 `pip install .`。

构建：

```bash
docker build -t sycl-infer-ui -f docker/Dockerfile.ui .
```

### 8.2.1 前端资源

资源随 Python 包分发（`package-data`），由 FastAPI/StaticFiles 提供。
前端依赖由 `package.json`/`package-lock.json` 管理，`npm run build` 用 esbuild 把
`marked` + `DOMPurify` 打成 `web/vendor.mjs`；该生成物**不入库**（`.gitignore`/`.dockerignore`），
Docker 的 web 阶段生成后拷进运行时镜像。开发时 `--web-root src/ui/sycl_infer_ui/web`
直接从磁盘读，改前端无需重启（no-cache）。

### 8.3 compose（`docker/compose.ui.yaml`）

```yaml
services:
  ui:
    build:
      context: ..
      dockerfile: docker/Dockerfile.ui
    image: sycl-infer/ui:latest
    ports:
      - "9090:9090"
    environment:
      SYCL_INFER_ROUTER_URL: ${SYCL_INFER_ROUTER_URL:-http://host.docker.internal:8080}
      SYCL_INFER_ROUTER_TOKEN_FILE: /run/secrets/router-token
      SYCL_INFER_UI_TOKEN_FILE: /run/secrets/ui-token
    extra_hosts:
      - "host.docker.internal:host-gateway"
    secrets:
      - router-token
      - ui-token
    volumes:
      - ../src/ui/ui.example.json:/etc/sycl-infer/ui.json:ro
      - ui-workspace:/workspace
      - ui-metrics:/var/lib/sycl-infer
    command: ["--config", "/etc/sycl-infer/ui.json"]

secrets:
  router-token:
    file: ./secrets/router-token
  ui-token:
    file: ./secrets/ui-token

volumes:
  ui-workspace:
  ui-metrics:
```

### 8.4 指定 router API 地址

三种方式（优先级从高到低）：

1. `--router http://host:8080`
2. `SYCL_INFER_ROUTER_URL`
3. `ui.json` 的 `router.url`

Docker 推荐环境变量：

```bash
docker run --rm -p 9090:9090 \
  --add-host host.docker.internal:host-gateway \
  -e SYCL_INFER_ROUTER_URL=http://host.docker.internal:8080 \
  sycl-infer-ui
```

* router 在另一个容器：用 compose 的服务名（如 `http://router:8080`），同一网络。
* router 在宿主机：`host.docker.internal`（Linux 加 `--add-host`），或 `--network host`
  （Linux；此时可直接 `http://127.0.0.1:8080`）。
* token 用文件挂载，不放进环境变量（`docker inspect` 可见环境变量）。

### 8.5 Worker 控制面在容器里的可达性

worker 控制面默认只监听 `127.0.0.1`。UI 在容器里时：

* `--network host`：可直接访问（推荐同机部署）；
* 或给 worker 加 `--control-host 0.0.0.0 --control-token-file ...` 并让 UI 通过私网访问；
* 都不行时 UI 降级：只显示 router 的模型状态，不显示设备/KV/前缀缓存细节。

### 8.6 与 C++ 构建及 CI 的关系

`src/ui` 不改变 `CMakeLists.txt`，也不影响 `sycl-infer`/`sycl-infer-router` 的构建。
镜像由 `docker/Dockerfile.ui` 构建；`ci/docker.ui.Jenkinsfile` 单独发布 UI 镜像，
`ci/docker.Jenkinsfile` 的 `IMAGE_TARGET` 增加 `ui`，与其它镜像一起打包/推送。

---

## 9. 测试计划

后端 hermetic（无 GPU、无模型、无外网；需要外网的用例只打本地假服务器）：

| 测试 | 覆盖 |
|---|---|
| `test_config.py` | 优先级（CLI/env/文件）、JSONC、未知字段、`${VAR}` 展开、路径校验、非 loopback 警告 |
| `test_jsonc.py` | 行/块注释、字符串里的 `//`、转义、非法输入 |
| `test_usage.py` | SSE 跨 chunk 拆分、`\r\n\r\n`、usage 帧、reasoning/content/tool_calls 首 token、`[DONE]`、错误帧、多 choice |
| `test_metrics.py` | 计数、per-model、命中率（分母 0）、TTFT/decode/平均 prefill 公式（token 加权、空样本为 `null`）、窗口过滤、ring 溢出、reset、落盘/装载 |
| `test_snapshot.py` | router `/health` + `/router/status` + 控制面报告 fixture 的合并；缺失、陈旧、控制面不可达 |
| `test_control.py` | 假 JSON-RPC worker：hello/stats、协议版本、错误 token、超时、重连退避 |
| `test_gateway.py` | 假上游 ASGI/uvicorn：非流式透传、SSE 逐帧、usage 采集、include_usage 强制/抑制、客户端断连 → 上游取消 |
| `test_hooks.py` | 子进程与 in-process、注入 system/消息/参数、链式顺序、超时 kill、`on_error`、短路、响应头、`after_response`、跨脚本共享状态、脚本列表与刷新（两种模式、坏脚本不破坏在跑 hook、文件缺失） |
| `test_api_hooks.py` | `/ui/api/hooks` 列表字段与 `/ui/api/hooks/refresh`（全部/按名、坏脚本返回 `ok:false`、未知名字 404） |
| `test_python_tools.py` | describe/execute 协议、多个工具、名字冲突、超时、输出截断、stderr 捕获、环境变量 |
| `test_builtin_tools.py` | curl：本地服务器、重定向、私网拒绝、大小/超时截断、协议限制；bash：默认关闭、审批 deny、超时 kill、输出上限、env 剔除、cwd 限制 |
| `test_mcp.py` | 假 MCP server（stdio）：列工具、命名空间、调用、文本/结构化/错误结果、server 崩溃重连 |
| `test_static.py` | 资源查找、MIME、ETag、`/` → index、未知路径 404、CSP 头 |

前端：纯逻辑模块（`lib/sse.js`、`lib/stats.js`、消息累积器）提供 `web/tests/*.test.mjs`，
有 Node 的环境用 `node --test` 手动运行；不把 Node 变成构建依赖。
DOM 交互用人工矩阵：Chrome/Firefox/Edge，三档桌面宽度 + 手机宽度，
覆盖流式、停止、工具审批、MCP、图片/音频/视频、思考、hook 标记、错误、长会话、导入导出。

运行：

```bash
cd src/ui
python -m pytest
```

---

## 10. 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M1 Python 骨架 | `pyproject.toml`、FastAPI app、静态资源、`--web-root`、JSONC、`/health`、`/ui/api/config` | `pytest` 的 config/static 通过；`python -m sycl_infer_ui` 可启动 |
| M2 概况 | router 轮询、控制面客户端、`/ui/api/overview`、Dashboard 状态/设备/KV/前缀缓存 | 断网、控制面失败、模型 down 三种降级可见 |
| M3 账本 | `/v1` 网关、usage 解析、指标账本与落盘、统计卡片与图表 | gateway/metrics/usage 测试通过；断连取消测试 |
| M4 聊天核心 | 模型选择、会话 CRUD、流式、思考块、停止/重试、统计脚注、IndexedDB | 真实模型手测 + 导出/导入 |
| M5 扩展能力 | hook（注入）、Python 工具、MCP、内置 curl/bash、审批 UI、工具面板 | 每项至少一个端到端用例 + 安全用例 |
| M6 Docker 与加固 | 镜像、compose、router 地址配置、文档、完整测试矩阵 | `docker run` 连上 router；`pytest` 全绿 |

---

## 11. 风险与待定

| 风险 | 影响 | 应对 |
|---|---|---|
| **任意代码执行（hook/Python 工具/bash）** | 配置不当等于把机器交给脚本 | 默认最小权限；bash 默认关闭；审批；子进程超时；Docker 非 root/最小挂载；文档反复强调不是沙箱 |
| **MCP server / 工具描述是 prompt injection 载体** | 模型被诱导调用危险工具 | 工具审批是动作层防线；不自动批准 bash/curl；MCP server 由操作者配置 |
| **curl 的 SSRF** | 内网探测、云元数据 | 与 `url_fetch` 相同的地址分类，逐跳复检；默认禁止私网 |
| **子进程继承秘密** | router/MCP 令牌泄漏到 bash 输出 | 环境变量白名单；显式剔除已知敏感变量；日志脱敏 |
| **token 指标只覆盖经 UI 的流量** | 直连 router 的请求不计入 | 推荐 UI 作为唯一入口；界面标口径；后续可加 router metrics 端点替换数据源 |
| 多一跳代理 | 本地转发与内存拷贝 | 不缓冲、逐帧转发；生成是秒级，代理是毫秒级；记录一次对比 |
| Python 3.14 生态兼容 | 依赖暂不支持 3.14 | 锁定版本并在 Docker `python:3.14-slim` 里跑 CI；依赖尽量少 |
| 原生 JS 的可维护性 | 复杂度上升 | 严格模块边界、JSDoc、视图/组件分离；必要时后续评估框架 |
| 无鉴权 | 同端口任何人可读 worker 账目、发请求、跑工具 | 默认 loopback；非 loopback 要求 UI token；反向代理；Docker 内网 |
| Docker 网络 | 容器里连不到 router/控制面 | `host.docker.internal` + `host-gateway`，或 `--network host`；控制面不可达时降级 |
| 浏览器存储配额 | 长会话/大附件写失败 | 配额检查、导出、清理、图片保留数 |
| 模型能力不可发现 | 发图片才知道不支持 | 服务端错误内联；可选 per-model 覆盖 |
| prefill 只能估算 | 含排队/网络/视觉编码 | 明确 `≈`；TTFT 为主指标；未来 worker 若给 `prefill_ms` 再替换 |
| 工具执行边界 | `/ui/api/tools/exec` 是特权接口 | UI token/网络边界；审批是 UX 约定；文档写明信任模型 |

---

## 12. 参考

* **MCP**：Model Context Protocol 规范与官方 Python SDK（stdio / streamable HTTP）。
* **Open WebUI**：模型选择器、会话侧栏、管理型界面的信息密度。
* **LibreChat**：消息操作、工具调用卡片、分支与多模态输入的组织方式。
* **Jan**：本地优先、离线、轻量设置。
* **ChatGPT / Claude**：思考过程折叠块、流式状态、停止/重试的交互。
* **Grafana**：stat card + sparkline + 时间窗选择器的仪表盘布局。
* **vLLM / llama.cpp webui**：模型与 worker 状态表、请求日志表。
