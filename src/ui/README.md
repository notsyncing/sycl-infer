# sycl-infer-ui

Web dashboard and chat UI for `sycl-infer-router`, with an OpenAI-compatible
gateway in front of it.  Python 3.14, FastAPI, no SYCL/GPU dependency.
The browser app is Svelte 5 + Vite, built from `src/ui/frontend/`.

## What it does

* **概况** - router/worker state, device VRAM, KV pool, prefix-cache occupancy,
  and the request/token ledger: requests, prompt/completion/cached tokens,
  cache hit rate, TTFT, average prefill and decode speed.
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
address or credentials.  `after_response` hooks observe the finished request.

In the chat view every `before_request` hook that changed the request is shown
as its own unified diff, in run order, under the answer: each diff is the
increment against the previous hook's output, so the chain reads top to bottom.
The diffs travel in an SSE `ui-hooks` frame (or an `X-UI-Hook-Diffs` header on
non-streamed replies); they never change the OpenAI response body.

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
