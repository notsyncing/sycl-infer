"""MCP client manager.

Each configured server runs in its own asyncio task: the task owns the
connection context (and therefore the stdio child or HTTP client), lists the
tools, and executes calls from an internal queue.  Doing the calls in the
owning task avoids sharing the SDK's streams across tasks.

Tool names are namespaced as ``mcp__<server>__<tool>`` and sanitized to the
OpenAI function-name alphabet; the original name is kept for the actual call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from ..config import MCPServerConfig
from ..plugin_runner import build_child_env

log = logging.getLogger(__name__)

MAX_TOOL_NAME = 64


class MCPError(RuntimeError):
    pass


def _sanitize(part: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", part) or "_"


def _content_to_result(res: Any) -> dict[str, Any]:
    texts: list[str] = []
    attachments: list[dict[str, Any]] = []
    for c in getattr(res, "content", []) or []:
        t = getattr(c, "type", None)
        if t == "text":
            texts.append(str(getattr(c, "text", "")))
        elif t in ("image", "audio"):
            mime = str(getattr(c, "mimeType", "application/octet-stream"))
            data = str(getattr(c, "data", ""))
            attachments.append({"mime": mime, "name": f"{t}.bin", "data_base64": data})
            texts.append(f"[{t} omitted: {mime}, {len(data)} base64 chars]")
        elif t == "resource":
            r = getattr(c, "resource", None)
            text = getattr(r, "text", None)
            if text is not None:
                texts.append(str(text))
            else:
                uri = getattr(r, "uri", "")
                texts.append(f"[resource: {uri}]")
        elif t == "resource_link":
            texts.append(f"[resource link: {getattr(c, 'uri', '')}]")
        else:
            texts.append(str(c))
    structured = getattr(res, "structuredContent", None)
    if structured:
        texts.append(json.dumps(structured, ensure_ascii=False))
    return {
        "content": "\n".join(texts),
        "is_error": bool(getattr(res, "isError", False)),
        "attachments": attachments,
    }


class MCPManager:
    def __init__(self, servers: list[MCPServerConfig], *, startup_timeout_s: float = 30.0,
                 call_timeout_s: float = 60.0) -> None:
        self.servers = servers
        self.startup_timeout_s = startup_timeout_s
        self.call_timeout_s = call_timeout_s
        self._states: dict[str, dict[str, Any]] = {
            s.name: {"status": "starting", "error": "", "tools": 0, "reconnects": 0}
            for s in servers
        }
        self._queues: dict[str, asyncio.Queue[dict[str, Any]]] = {
            s.name: asyncio.Queue() for s in servers
        }
        self._tool_index: dict[str, tuple[str, str]] = {}
        self._tool_specs: dict[str, dict[str, Any]] = {}
        self._settled: dict[str, asyncio.Event] = {s.name: asyncio.Event() for s in servers}
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop = asyncio.Event()

    @property
    def enabled(self) -> bool:
        return bool(self.servers)

    def status(self) -> list[dict[str, Any]]:
        out = []
        for s in self.servers:
            st = dict(self._states[s.name])
            st.update({"name": s.name, "transport": s.transport,
                       "url": s.url if s.transport != "stdio" else ""})
            out.append(st)
        return out

    def specs(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._tool_specs.values()]

    async def start(self) -> None:
        for s in self.servers:
            self._tasks.append(asyncio.create_task(self._serve(s), name=f"mcp-{s.name}"))
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(ev.wait() for ev in self._settled.values())),
                    self.startup_timeout_s,
                )
            except TimeoutError:
                log.warning("MCP startup timed out after %.0fs", self.startup_timeout_s)

    def _install_tools(self, server: str, tools: list[Any]) -> None:
        for name, (owner, _) in list(self._tool_index.items()):
            if owner == server:
                self._tool_index.pop(name, None)
                self._tool_specs.pop(name, None)
        for t in tools:
            original = str(getattr(t, "name", ""))
            if not original:
                continue
            base = f"mcp__{_sanitize(server)}__{_sanitize(original)}"[:MAX_TOOL_NAME]
            name = base
            suffix = 2
            while name in self._tool_index:
                tail = f"_{suffix}"
                name = base[: MAX_TOOL_NAME - len(tail)] + tail
                suffix += 1
            schema = getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
            self._tool_index[name] = (server, original)
            self._tool_specs[name] = {
                "name": name,
                "description": str(getattr(t, "description", "") or ""),
                "parameters": schema,
                "source": "mcp",
                "server": server,
                "original_name": original,
            }

    def _client_for(self, srv: MCPServerConfig) -> Any:
        if srv.transport == "stdio":
            return Client(StdioServerParameters(
                command=srv.command, args=srv.args, env=build_child_env(srv.env), cwd=srv.cwd,
            ))
        # The HTTP client owns the headers; the transport owns the streams.
        return None

    async def _serve(self, srv: MCPServerConfig) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            st = self._states[srv.name]
            try:
                async with AsyncExitStack() as stack:
                    if srv.transport == "stdio":
                        client = Client(StdioServerParameters(
                            command=srv.command, args=srv.args,
                            env=build_child_env(srv.env), cwd=srv.cwd,
                        ))
                    else:
                        http = await stack.enter_async_context(
                            create_mcp_http_client(headers=srv.headers))
                        client = Client(streamable_http_client(srv.url, http_client=http))
                    client = await stack.enter_async_context(client)
                    listed = await asyncio.wait_for(client.list_tools(), self.startup_timeout_s)
                    self._install_tools(srv.name, list(getattr(listed, "tools", []) or []))
                    st.update({"status": "ready", "error": "",
                               "tools": len(getattr(listed, "tools", []) or [])})
                    backoff = 2.0
                    self._settled[srv.name].set()
                    await self._serve_calls(srv.name, client)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one server must not stop the UI
                st.update({"status": "down", "error": str(exc)})
                self._settled[srv.name].set()
                log.warning("MCP server '%s': %s", srv.name, exc)
            self._fail_queued(srv.name, MCPError(f"MCP server '{srv.name}' is not available"))
            if self._stop.is_set():
                break
            try:
                await asyncio.wait_for(self._stop.wait(), backoff)
            except TimeoutError:
                pass
            backoff = min(backoff * 2.0, 30.0)
            self._states[srv.name]["reconnects"] += 1

    async def _serve_calls(self, server: str, client: Any) -> None:
        q = self._queues[server]
        while not self._stop.is_set():
            get_task = asyncio.create_task(q.get())
            stop_task = asyncio.create_task(self._stop.wait())
            done, pending = await asyncio.wait({get_task, stop_task},
                                              return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if get_task in done:
                req = get_task.result()
                try:
                    res = await asyncio.wait_for(
                        client.call_tool(req["name"], req["args"],
                                         read_timeout_seconds=self.call_timeout_s),
                        self.call_timeout_s + 5.0,
                    )
                    if not req["future"].done():
                        req["future"].set_result(res)
                except Exception as exc:  # noqa: BLE001 - delivered to the caller
                    if not req["future"].done():
                        req["future"].set_exception(exc)
            if stop_task in done and self._stop.is_set():
                return

    def _fail_queued(self, server: str, exc: Exception) -> None:
        q = self._queues[server]
        while not q.empty():
            req = q.get_nowait()
            if not req["future"].done():
                req["future"].set_exception(exc)

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        entry = self._tool_index.get(tool_name)
        if entry is None:
            raise MCPError(f"unknown MCP tool '{tool_name}'")
        server, original = entry
        st = self._states[server]
        if st["status"] != "ready":
            raise MCPError(f"MCP server '{server}' is {st['status']}: {st['error']}")
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._queues[server].put({"name": original, "args": args, "future": fut})
        res = await asyncio.wait_for(fut, self.call_timeout_s + 10.0)
        return _content_to_result(res)

    async def close(self) -> None:
        self._stop.set()
        for name in self._queues:
            self._fail_queued(name, MCPError("shutting down"))
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
