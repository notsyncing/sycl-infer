# sycl-infer-ui

Web dashboard and chat UI for `sycl-infer-router`, with an OpenAI-compatible
gateway in front of it.  Python 3.14, FastAPI, no SYCL/GPU dependency.
The browser app is Svelte 5 + Vite, built from `src/ui/frontend/`.

## What it does

* **概况** - router/worker state, device VRAM, KV pool, prefix-cache occupancy,
  the request/token ledger (requests, prompt/completion/cached tokens, cache
  hit rate, TTFT, average prefill and decode speed), the live request list and
  the last 100 finished requests.  Both lists carry the client address (peer
  address plus the proxy's `X-Forwarded-For` when one is in front); a live
  request shows its phase, prefill progress and generated tokens, refreshed
  every second.  The gateway tags each upstream request with its own
  `X-Request-Id`, and the worker echoes it in the control-plane report, so the
  prefill bar is the scheduler's real progress (including a whole-prompt
  forward that chunks internally), not an estimate.  Worker sequences with no
  matching UI request (another client talking to the router) are listed as
  external rows without an address.
* **模型** - the loaded model list with its worker (HTTP address, pid, device
  group, budgets, control-plane report), plus tools, MCP servers and hooks.
* **聊天** - conversations, streaming, reasoning blocks, tool calls (MCP,
  Python, built-in), image/audio/video messages, per-answer TTFT/prefill/decode.
* **网关** - `/v1/*` is proxied to the router, so clients can use this port as
  the single entry point.  Token metrics cover requests that pass through it.
* **设置** - theme, chat defaults, UI token, and export/clear of the local data.

## Frontend

The Svelte app lives in `src/ui/frontend/`:

* **Svelte 5** (runes) + **Vite** + **Tailwind CSS 4**.
* **shadcn-svelte** components in `src/lib/components/ui/` (bits-ui primitives,
  the `vega` style).
* **Svelte AI Elements** in `src/lib/components/ai-elements/` - the chat is
  built from `Message`, `Response`, `Reasoning`, `Tool`, `Conversation`,
  `Loader` and `Shimmer`.
* Pages are `src/lib/pages/{dashboard,models,chat,settings}.svelte`; the chat
  state machine is `src/lib/chat/chat-store.svelte.ts`; conversations and
  messages are stored in the browser's IndexedDB (the schema is unchanged
  from the pre-Svelte UI, so existing conversations survive the rewrite).

`npm run build` writes the static bundle to `sycl_infer_ui/web/` (generated,
not committed). `npm run dev` starts Vite on :5173 and proxies `/ui/api`,
`/health` and `/v1` to a UI server on :9090.

## Quick start

```bash
cd src/ui
python3.14 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# Build the browser app (the output is not committed)
cd frontend
npm install
npm run build            # -> ../../sycl_infer_ui/web/

# Point at a running router (and optionally its config for worker stats)
cd ..
sycl-infer-ui --router http://127.0.0.1:8080 --router-config /path/to/router.json
# open http://127.0.0.1:9090/
```

Or with a config file:

```bash
sycl-infer-ui --config ui.example.json
```

Every option also has an environment variable (`SYCL_INFER_ROUTER_URL`,
`SYCL_INFER_UI_LISTEN`, `SYCL_INFER_ROUTER_TOKEN_FILE`, ...).  Precedence:
CLI > environment > `ui.json` > defaults.

## Hooks

A hook is a Python script listed in `hooks.scripts` that runs when a request
arrives.  `before_request` can inject content into the OpenAI request:

```python
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def inject(req, ctx):
    req.inject_system("Current time: " + ctx.now().isoformat())
    req.messages.append({"role": "system", "content": "Cite the injected context."})

if __name__ == "__main__":
    main()
```

The default mode is `subprocess` (enforced timeout); `in_process` is available
for trusted scripts.  Hooks rewrite the request body only - never the upstream
address or credentials.  `after_response` hooks observe the finished request:
the full assembled message (answer, thinking text and tool calls), whether the
response was streamed or not.

Hooks in one UI process share an in-memory store through `ctx.shared`, so a
`before_request` hook can leave data for the `after_response` hook of the same
request:

```python
@hook("before_request")
def remember(req, ctx):
    ctx.shared["req:" + ctx.request_id] = {"model": ctx.model}

@hook("after_response")
def report(resp, ctx):
    entry = ctx.shared.pop("req:" + ctx.request_id, None)
    ctx.log(f"finished: {entry}")
```

`ctx.shared` is a dict-like snapshot: `set`, `update`, `del`, `pop`, `clear`
are recorded and committed atomically by the UI process after the script
exits (a failed script commits nothing; `subprocess` and `in_process` behave
identically).  Keys are global - namespace them yourself.  The store is capped
at 1 MiB, never written to disk, and is gone when the UI process exits.

### Reloading an edited hook

The Hooks card of the web UI lists every configured script (file path, mtime,
declared events) and has a refresh button per script; `POST
/ui/api/hooks/refresh` with `{"name": "..."}` (or `{}` for all) does the same
over HTTP.  A `subprocess` script is re-read on every call anyway, so an edit
is live immediately; an `in_process` script is cached and the refresh drops the
module and its registrations before re-executing it.  A script that no longer
loads is reported and the old code keeps serving.  Only the hook file itself
is reloaded - helper modules it imports stay in `sys.modules`.

### Using the engine from a hook

A hook or Python tool can import the project's own binding - no vendoring or
build step in the script:

```python
import sycl_infer as si
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def classify(req, ctx):
    with si.Model("/models/classifier.gguf", device="cpu") as m:
        label = m.generate(req.messages[-1]["content"], max_tokens=8).text
    req.inject_system(f"input class: {label}")

if __name__ == "__main__":
    main()
```

The UI finds the binding for the script: an installed `sycl_infer` in its
interpreter, else the source checkout's `python/` directory.  The native engine
library comes from the wheel's bundled `_lib`, or from `SYCL_INFER_LIB` (with
`LD_LIBRARY_PATH` for the oneAPI runtime), which the UI passes to the script's
process.  Configure the `plugin` section (`python_path`, `env`) when the
binding or its runtime lives elsewhere.  With `mode: in_process` the engine runs
inside the UI process, so a model loaded there lives until the UI exits - keep
that mode for trusted, short-lived scripts.

### Calling the worker's C API

Loading a second copy of the model in a hook is usually wasteful.  When the
worker exposes its **C API plane** (`--capi-port`, and `capi` on its entry in
the router config), a hook can call everything the Python binding offers on the
model it already has loaded - generate/chat (blocking or streaming), tokenize,
info/stats, and the research probes:

```python
from sycl_infer_ui.plugin import hook, main, capi

@hook("before_request")
def probe(req, ctx):
    w = capi.client(ctx)
    label = w.chat([{"role": "user", "content": "classify: " + req.messages[-1]["content"]}],
                   options={"max_tokens": 8, "temperature": 0}).text
    act = w.capture_ffn(["apple", "pear"], layer=-1)
    sim = w.similarity(w.pattern(act))
    req.inject_system(f"class={label} sim={sim[0][1]:.2f}")

if __name__ == "__main__":
    main()
```

`ctx.capi` is resolved from the model's `capi` entry in the router config, or
from `capi.url` in `ui.json`.  Generation goes through the worker's continuous
batching; a capture pauses admission and waits for in-flight requests
(`wait_ms`, default 5 s) because it resets the engine's per-slot state, and
`wait_ms: 0` refuses unless the worker is idle.  Tensors are base64 float32, so
no numpy is needed.  See `docs/design/09-server.md` §9 for the protocol.

## Tools

Built-in: `curl` (structured HTTP fetch with the same SSRF policy as the C++
server) and `bash` (workspace command execution).  `bash` is **off by default**
and both default to `approval: "ask"`.

External Python tools use the same helper:

```python
from sycl_infer_ui.plugin import tool, main

@tool(name="word_count", description="Count words",
      parameters={"type": "object", "properties": {"text": {"type": "string"}},
                  "required": ["text"]})
def word_count(args, ctx):
    return {"content": str(len(args["text"].split()))}

if __name__ == "__main__":
    main()
```

MCP servers are configured under `mcp.servers` (stdio or streamable HTTP);
their tools appear as `mcp__<server>__<tool>`.

Tool execution goes through `POST /ui/api/tools/exec`, called by the chat page
after the user approves a tool card.  External `/v1` clients keep the standard
OpenAI behaviour: they receive `tool_calls` and execute them themselves.

## Security

The UI is a privileged local service: it can hold the router token, reach
worker control planes, and run the configured tools (including bash).

* It binds `127.0.0.1` by default.  For a non-loopback address, use
  `--ui-token-file` and a reverse proxy.
* `bash`, Python tools and hooks execute arbitrary code with the UI user's
  privileges.  They are not sandboxed; the container/OS user is the boundary.
  Child processes get a scrubbed environment (no router/control/MCP/UI tokens).
* `curl` resolves every address and rejects non-public ones unless
  `allow_private` is set; every redirect is re-checked.
* There is no multi-user account system and no server-side chat storage;
  conversations live in the browser's IndexedDB.
* The page ships with a Content-Security-Policy: `script-src 'self'` (no inline
  script), `style-src 'self' 'unsafe-inline'` (component style attributes).

## Docker

The frontend is built in a Node stage and only the static output is copied into
the Python image.

```bash
# build from the repository root
docker build -t sycl-infer-ui -f docker/Dockerfile.ui .

docker run --rm -p 9090:9090 \
  --add-host host.docker.internal:host-gateway \
  -e SYCL_INFER_ROUTER_URL=http://host.docker.internal:8080 \
  sycl-infer-ui
```

Or `SYCL_INFER_ROUTER_URL=... docker compose -f docker/compose.ui.yaml up --build`
(create `docker/secrets/router-token` and `docker/secrets/ui-token` first).
The router address is always configurable: `--router`, `SYCL_INFER_ROUTER_URL`,
or `router.url` in `ui.json`.

Worker control-plane stats need the UI to reach the workers' control ports.
They listen on `127.0.0.1` by default; use `--network host` on Linux, or bind
the control plane to a reachable address.  Without it the UI still shows the
router's model state (the detail block is marked unavailable).

## Tests

```bash
cd src/ui
python -m pytest                     # backend, hermetic

cd frontend
npm run check                        # svelte-check (types + a11y)
```

Hermetic: no GPU, no model, no external network (local fake HTTP/MCP servers
only).  The browser app is tested end to end against a running UI with
Playwright in development.
