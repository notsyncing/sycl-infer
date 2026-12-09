"""Request/response hooks: configurable Python scripts around the gateway.

A ``before_request`` hook may rewrite the OpenAI request body (inject system
content, append messages, change sampling fields, add tools) or short-circuit
it.  An ``after_response`` hook observes the finished request and cannot change
what was already sent.

Both run through the same plugin protocol as tools; by default out of process,
where a timeout is a real kill.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .config import HookConfig
from .plugin_runner import PluginTimeout, run_plugin

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 1_048_576


class HookRejected(RuntimeError):
    pass


@dataclass
class HookOutcome:
    body: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    short: dict[str, Any] | None = None
    ms: float = 0.0
    names: list[str] = field(default_factory=list)


class HookManager:
    def __init__(self, specs: list[HookConfig], max_concurrency: int = 4) -> None:
        self.specs = specs
        self._sem = asyncio.Semaphore(max_concurrency)
        self._tasks: set[asyncio.Task[Any]] = set()

    def _matches(self, spec: HookConfig, model: str, path: str) -> bool:
        if spec.match_model and model not in spec.match_model:
            return False
        return not spec.match_path or any(fnmatch.fnmatch(path, p) for p in spec.match_path)

    @staticmethod
    def _context(request_id: str, model: str, path: str, client: str) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "model": model,
            "path": path,
            "client": client,
            "started_at": datetime.now(UTC).isoformat(),
        }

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
            try:
                async with self._sem:
                    res = await run_plugin(
                        spec.path, payload, mode=spec.mode,
                        timeout_s=spec.timeout_ms / 1000.0, env=spec.env, cwd=spec.cwd,
                        max_output=spec.max_output_bytes,
                    )
                if not res.get("ok"):
                    raise RuntimeError(str(res.get("error", "hook failed")))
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
                    break
                out.names.append(spec.name)
            except (PluginTimeout, Exception) as exc:
                msg = f"hook '{spec.name}': {exc}"
                log.warning("%s", msg)
                if spec.on_error == "reject":
                    raise HookRejected(msg) from exc
                out.notes.append(msg)
        out.ms = (time.monotonic() - t0) * 1000.0
        return out

    def spawn_after_response(self, *, request_id: str, model: str, path: str, client: str,
                             status: int, usage: dict[str, Any] | None, text: str,
                             timings: dict[str, Any]) -> None:
        specs = [s for s in self.specs if "after_response" in s.events and self._matches(s, model, path)]
        if not specs:
            return
        task = asyncio.create_task(self._after(request_id, model, path, client, status, usage,
                                               text, timings, specs))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _after(self, request_id: str, model: str, path: str, client: str, status: int,
                     usage: dict[str, Any] | None, text: str, timings: dict[str, Any],
                     specs: list[HookConfig]) -> None:
        payload_common = {
            "protocol": 1,
            "kind": "hook",
            "event": "after_response",
            "context": self._context(request_id, model, path, client),
            "response": {
                "status": status,
                "usage": usage or {},
                "text": text[:65536],
                "timings": timings,
            },
        }
        for spec in specs:
            payload = dict(payload_common, script=spec.name)
            try:
                async with self._sem:
                    res = await run_plugin(
                        spec.path, payload, mode=spec.mode,
                        timeout_s=spec.timeout_ms / 1000.0, env=spec.env, cwd=spec.cwd,
                        max_output=spec.max_output_bytes,
                    )
                if not res.get("ok"):
                    log.warning("hook '%s' (after_response): %s", spec.name, res.get("error"))
            except Exception as exc:  # noqa: BLE001 - the response is already sent
                log.warning("hook '%s' (after_response): %s", spec.name, exc)

    async def wait_pending(self, timeout_s: float = 5.0) -> None:
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=timeout_s)
