"""Worker control-plane client (JSON-RPC 2.0 over TCP, NDJSON).

The C++ worker's control plane is documented in docs/design/16-router.md §5:
one JSON value per line, a ``hello`` handshake carrying the protocol version
and the shared token, then ordinary requests matched by id.  The router has a
C++ client; this is the Python one, used for the device/KV/prefix-cache numbers
the router itself does not expose over HTTP.

The wire format is a contract between two implementations, so the tests replay
fixed frames instead of only exercising this client against itself.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from .config import RouterModel

PROTOCOL_VERSION = 2


class ControlError(RuntimeError):
    pass


class ControlClient:
    def __init__(self, host: str, port: int, token: str = "") -> None:
        self.host = host
        self.port = port
        self.token = token
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._next_id = 1
        self._lock = asyncio.Lock()

    async def connect(self, timeout_s: float = 2.0) -> None:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, limit=1 << 20), timeout_s
        )
        self._reader, self._writer = reader, writer
        try:
            await self.call("hello", {"protocol": PROTOCOL_VERSION, "token": self.token},
                            timeout_s=timeout_s)
        except Exception:
            await self.close()
            raise

    async def call(self, method: str, params: dict[str, Any] | None = None,
                   timeout_s: float = 5.0) -> dict[str, Any]:
        if self._reader is None or self._writer is None:
            raise ControlError("not connected")
        async with self._lock:
            rid = self._next_id
            self._next_id += 1
            req = {"jsonrpc": "2.0", "id": rid, "method": method}
            if params is not None:
                req["params"] = params
            self._writer.write((json.dumps(req) + "\n").encode())
            await self._writer.drain()
            try:
                line = await asyncio.wait_for(self._reader.readline(), timeout_s)
            except TimeoutError as exc:
                raise ControlError(f"{method}: timeout") from exc
            if not line:
                raise ControlError(f"{method}: connection closed")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ControlError(f"{method}: invalid JSON from worker") from exc
            if not isinstance(msg, dict) or msg.get("id") != rid:
                raise ControlError(f"{method}: mismatched response id")
            if "error" in msg:
                err = msg["error"]
                text = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ControlError(f"{method}: {text}")
            result = msg.get("result")
            if not isinstance(result, dict):
                raise ControlError(f"{method}: result is not an object")
            return result

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:  # noqa: BLE001, S110 - a broken pipe must not fail shutdown
                pass
        self._reader = self._writer = None


class WorkerPoller:
    """Polls each LLM worker's control plane and keeps the last report."""

    def __init__(self, models: list[RouterModel], poll_s: float = 1.0) -> None:
        self.models = [m for m in models if m.backend == "llm" and m.control_port > 0]
        self.poll_s = poll_s
        self._clients: dict[str, ControlClient] = {}
        self._state: dict[str, dict[str, Any]] = {
            m.id: {"reachable": False, "report": None, "error": "", "at": 0.0,
                   "next_try": 0.0, "backoff": 2.0}
            for m in self.models
        }
        self._stop = asyncio.Event()

    def has_work(self) -> bool:
        return bool(self.models)

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        out = []
        for m in self.models:
            st = self._state[m.id]
            out.append({
                "id": m.id,
                "device_group": m.device_group,
                "vram_budget_mb": m.vram_budget_mb,
                "kv_cap_mb": m.kv_cap_mb,
                "max_slots": m.max_slots,
                "reachable": bool(st["reachable"]),
                "age_s": round(now - st["at"], 3) if st["at"] else None,
                "error": st["error"],
                "report": st["report"],
            })
        return out

    async def _poll_one(self, m: RouterModel) -> None:
        st = self._state[m.id]
        now = time.monotonic()
        if now < st["next_try"]:
            return
        cli = self._clients.get(m.id)
        try:
            if cli is None:
                cli = ControlClient(m.control_host, m.control_port, m.control_token)
                await cli.connect()
                self._clients[m.id] = cli
            report = await cli.call("stats")
            st.update({"reachable": True, "report": report, "error": "",
                       "at": time.monotonic(), "backoff": 2.0, "next_try": 0.0})
        except Exception as exc:  # noqa: BLE001 - recorded in the state, shown in the UI
            st.update({"reachable": False, "error": str(exc), "at": time.monotonic()})
            st["next_try"] = time.monotonic() + st["backoff"]
            st["backoff"] = min(st["backoff"] * 2.0, 30.0)
            if cli is not None:
                await cli.close()
                self._clients.pop(m.id, None)

    async def poll_once(self) -> None:
        if self.models:
            await asyncio.gather(*(self._poll_one(m) for m in self.models))

    async def run(self) -> None:
        while not self._stop.is_set():
            await self.poll_once()
            try:
                await asyncio.wait_for(self._stop.wait(), self.poll_s)
            except TimeoutError:
                pass

    def stop(self) -> None:
        self._stop.set()

    async def close(self) -> None:
        self.stop()
        for cli in list(self._clients.values()):
            await cli.close()
        self._clients.clear()
