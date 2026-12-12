"""Request/response hooks: configurable Python scripts around the gateway.

A ``before_request`` hook may rewrite the OpenAI request body (inject system
content, append messages, change sampling fields, add tools) or short-circuit
it.  An ``after_response`` hook observes the finished request - the assembled
answer, thinking text and tool calls - and cannot change what was already sent.

Both run through the same plugin protocol as tools; by default out of process,
where a timeout is a real kill.
"""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .config import CapiEndpoint, HookConfig, PluginConfig
from .plugin_runner import PluginTimeout, run_plugin
from .shared import SharedStore

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 1_048_576
# One hook's rendered diff is capped: an injected document can be most of the
# request, and the whole chain travels back to the browser inside an SSE frame.
MAX_DIFF_CHARS = 32_768


def _body_view(body: dict[str, Any]) -> list[str]:
    """One line per request field, one line per message.

    A pretty-printed JSON diff repeats every unchanged field of a message
    around a one-word change; keeping each message on a single line makes a
    hook's increment readable and the context small.
    """
    lines: list[str] = []
    for key, value in body.items():
        if key == "messages" and isinstance(value, list):
            lines.append(f'"{key}": [')
            for message in value:
                lines.append("  " + json.dumps(message, ensure_ascii=False) + ",")
            lines.append("],")
        else:
            lines.append(f'"{key}": ' + json.dumps(value, ensure_ascii=False) + ",")
    return lines


def diff_body(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Unified diff of one hook's input and output, "" when unchanged."""
    if before == after:
        return ""
    text = "\n".join(difflib.unified_diff(
        _body_view(before), _body_view(after),
        fromfile="before", tofile="after", lineterm="", n=2))
    if len(text) > MAX_DIFF_CHARS:
        text = text[:MAX_DIFF_CHARS] + "\n… (truncated)"
    return text


class HookRejected(RuntimeError):
    pass


@dataclass
class HookOutcome:
    body: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    short: dict[str, Any] | None = None
    ms: float = 0.0
    names: list[str] = field(default_factory=list)
    # One entry per hook that changed the request (or failed), in run order:
    # {"name", "ms", "diff"} or {"name", "ms", "error"}.
    diffs: list[dict[str, Any]] = field(default_factory=list)


class HookManager:
    def __init__(self, specs: list[HookConfig], max_concurrency: int = 4,
                 plugin: PluginConfig | None = None,
                 capi: Callable[[str], CapiEndpoint | None] | None = None,
                 shared: SharedStore | None = None) -> None:
        self.specs = specs
        self.plugin = plugin
        # model id -> C API plane endpoint, so a hook can call the worker
        # that already holds the model instead of loading its own copy.
        self.capi = capi
        # Cross-script state for this process's lifetime.  It is in-memory
        # only: nothing is persisted and it is gone when the process exits.
        self.shared = shared if shared is not None else SharedStore()
        self._sem = asyncio.Semaphore(max_concurrency)
        self._tasks: set[asyncio.Task[Any]] = set()

    def _matches(self, spec: HookConfig, model: str, path: str) -> bool:
        if spec.match_model and model not in spec.match_model:
            return False
        return not spec.match_path or any(fnmatch.fnmatch(path, p) for p in spec.match_path)

    def _context(self, request_id: str, model: str, path: str, client: str) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "request_id": request_id,
            "model": model,
            "path": path,
            "client": client,
            "started_at": datetime.now(UTC).isoformat(),
            # A snapshot: the script returns its mutations and they are
            # applied after it exits, never while it runs.
            "shared": self.shared.snapshot(),
        }
        if self.capi is not None:
            ep = self.capi(model)
            if ep is not None:
                # A hook is arbitrary trusted code with this process's
                # privileges: the boundary is the OS user, not the token (see
                # the doc's trust model).  Only this plane's token travels,
                # never the router's or the control plane's.
                ctx["capi"] = {"url": ep.url, "token": ep.token,
                                   "timeout_s": ep.timeout_s, "model": model}
        return ctx

    async def run_before_request(self, body: dict[str, Any], *, request_id: str,
                                 model: str, path: str, client: str) -> HookOutcome:
        t0 = time.monotonic()
        out = HookOutcome(body=body)
        if not self.specs:
            return out
        for spec in self.specs:
            if "before_request" not in spec.events or not self._matches(spec, model, path):
                continue
            payload = {
                "protocol": 1,
                "kind": "hook",
                "event": "before_request",
                "script": spec.name,
                "request": out.body,
                "context": self._context(request_id, model, path, client),
            }
            before = json.loads(json.dumps(out.body))
            hook_t0 = time.monotonic()
            try:
                async with self._sem:
                    res = await run_plugin(
                        spec.path, payload, mode=spec.mode,
                        timeout_s=spec.timeout_ms / 1000.0, env=spec.env, cwd=spec.cwd,
                        max_output=spec.max_output_bytes, plugin=self.plugin,
                    )
                if not res.get("ok"):
                    raise RuntimeError(str(res.get("error", "hook failed")))
                # Commit the script's shared-state edits before its request
                # rewrite is used, so a rejected commit fails the whole hook.
                self.shared.apply(res.get("shared"))
                req = res.get("request")
                if isinstance(req, dict):
                    if len(json.dumps(req, ensure_ascii=False)) > MAX_BODY_BYTES:
                        raise RuntimeError(f"the rewritten request exceeds {MAX_BODY_BYTES} bytes")
                    out.body = req
                notes = res.get("notes")
                if isinstance(notes, list):
                    out.notes.extend(str(n) for n in notes)
                short = res.get("short_circuit")
                if isinstance(short, dict):
                    out.short = short
                    out.names.append(spec.name)
                    self._record_diff(out, spec.name, before, hook_t0)
                    break
                out.names.append(spec.name)
                self._record_diff(out, spec.name, before, hook_t0)
            except (PluginTimeout, Exception) as exc:
                msg = f"hook '{spec.name}': {exc}"
                log.warning("%s", msg)
                out.diffs.append({"name": spec.name,
                                  "ms": round((time.monotonic() - hook_t0) * 1000.0, 1),
                                  "error": msg})
                if spec.on_error == "reject":
                    raise HookRejected(msg) from exc
                out.notes.append(msg)
        out.ms = (time.monotonic() - t0) * 1000.0
        return out

    @staticmethod
    def _record_diff(out: HookOutcome, name: str, before: dict[str, Any],
                     t0: float) -> None:
        text = diff_body(before, out.body)
        if text:
            out.diffs.append({"name": name,
                              "ms": round((time.monotonic() - t0) * 1000.0, 1),
                              "diff": text})

    def spawn_after_response(self, *, request_id: str, model: str, path: str, client: str,
                             status: int, usage: dict[str, Any] | None, text: str,
                             timings: dict[str, Any],
                             message: dict[str, Any] | None = None,
                             finish_reason: str = "",
                             choices: list[dict[str, Any]] | None = None) -> None:
        specs = [s for s in self.specs if "after_response" in s.events and self._matches(s, model, path)]
        if not specs:
            return
        task = asyncio.create_task(self._after(request_id, model, path, client, status, usage,
                                               text, timings, message, finish_reason, choices,
                                               specs))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _after(self, request_id: str, model: str, path: str, client: str, status: int,
                     usage: dict[str, Any] | None, text: str, timings: dict[str, Any],
                     message: dict[str, Any] | None, finish_reason: str,
                     choices: list[dict[str, Any]] | None,
                     specs: list[HookConfig]) -> None:
        msg = message if isinstance(message, dict) else {"role": "assistant", "content": text}
        entries = choices if isinstance(choices, list) and choices else [
            {"index": 0, "finish_reason": finish_reason, "text": text, "message": msg}]
        first = entries[0] if isinstance(entries[0], dict) else {}
        first_msg = first.get("message") if isinstance(first.get("message"), dict) else msg
        # ``message`` is the assembled assistant turn (content, thinking and
        # tool calls) of choice 0; ``choices`` holds every choice of an n > 1
        # response.  The flat fields mirror choice 0 so a hook needs no shape
        # knowledge for the common case, and ``text`` stays the full text for
        # hooks written against the older payload.
        payload_common = {
            "protocol": 1,
            "kind": "hook",
            "event": "after_response",
            "response": {
                "status": status,
                "usage": usage or {},
                "finish_reason": first.get("finish_reason") or finish_reason,
                "text": first.get("text", text),
                "content": first_msg.get("content") or "",
                "reasoning": first_msg.get("reasoning_content") or "",
                "tool_calls": first_msg.get("tool_calls") or [],
                "message": first_msg,
                "choices": entries,
                "timings": timings,
            },
        }
        for spec in specs:
            # The context is rebuilt per hook so a later after_response hook
            # sees what an earlier one committed to the shared store.
            payload = dict(payload_common, script=spec.name,
                           context=self._context(request_id, model, path, client))
            try:
                async with self._sem:
                    res = await run_plugin(
                        spec.path, payload, mode=spec.mode,
                        timeout_s=spec.timeout_ms / 1000.0, env=spec.env, cwd=spec.cwd,
                        max_output=spec.max_output_bytes, plugin=self.plugin,
                    )
                if not res.get("ok"):
                    log.warning("hook '%s' (after_response): %s", spec.name, res.get("error"))
                else:
                    self.shared.apply(res.get("shared"))
            except Exception as exc:  # noqa: BLE001 - the response is already sent
                log.warning("hook '%s' (after_response): %s", spec.name, exc)

    async def wait_pending(self, timeout_s: float = 5.0) -> None:
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=timeout_s)
