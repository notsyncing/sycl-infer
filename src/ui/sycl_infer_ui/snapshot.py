"""Merge the router's view, the workers' control reports and the UI ledger."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .control import WorkerPoller
from .hooks import HookManager
from .metrics import Metrics
from .router_client import LastGood, RouterClient
from .tools.registry import ToolRegistry


class Snapshot:
    def __init__(self, router: RouterClient, poller: WorkerPoller, metrics: Metrics,
                 tools: ToolRegistry, hooks: HookManager, poll_s: float = 1.0) -> None:
        self.router = router
        self.poller = poller
        self.metrics = metrics
        self.tools = tools
        self.hooks = hooks
        self.poll_s = poll_s
        self.health = LastGood()
        self.status = LastGood()
        self.models = LastGood()
        self._stop = asyncio.Event()

    async def refresh_router(self) -> None:
        code, body, err = await self.router.health()
        if code == 200 and isinstance(body, dict):
            self.health.set(body)
        else:
            self.health.fail(err or f"HTTP {code}")
        code, body, err = await self.router.status()
        if code == 200 and isinstance(body, dict):
            self.status.set(body)
        else:
            self.status.fail(err or f"HTTP {code}")
        code, body, err = await self.router.models()
        if code == 200 and isinstance(body, dict):
            self.models.set(body)
        else:
            self.models.fail(err or f"HTTP {code}")

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.refresh_router()
            except Exception:  # noqa: BLE001, S110 - the next poll retries
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), self.poll_s)
            except TimeoutError:
                pass

    def stop(self) -> None:
        self._stop.set()

    def _model_entries(self) -> dict[str, dict[str, Any]]:
        body = self.models.value
        out: dict[str, dict[str, Any]] = {}
        if isinstance(body, dict) and isinstance(body.get("data"), list):
            for e in body["data"]:
                if isinstance(e, dict) and isinstance(e.get("id"), str):
                    out[e["id"]] = e
        return out

    def workers(self) -> list[dict[str, Any]]:
        status = self.status.value if isinstance(self.status.value, dict) else {}
        status_models = status.get("models") if isinstance(status.get("models"), dict) else {}
        entries = self._model_entries()
        control = {c["id"]: c for c in self.poller.snapshot()}

        ids = list(dict.fromkeys(list(status_models) + list(control) + list(entries)))
        out: list[dict[str, Any]] = []
        for mid in ids:
            s = status_models.get(mid, {})
            s = s if isinstance(s, dict) else {}
            e = entries.get(mid, {})
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            ctl = control.get(mid)
            w: dict[str, Any] = {
                "id": mid,
                "state": s.get("state", "unknown"),
                "pid": s.get("pid"),
                "restarts": s.get("restarts", 0),
                "http": s.get("http", ""),
                "backend": s.get("backend", e.get("backend", "llm")),
                "device_group": s.get("device_group", ctl["device_group"] if ctl else "default"),
                "remote": bool(s.get("remote", False)),
                "last_error": s.get("last_error", ""),
                "advertised_id": s.get("advertised_id", ""),
                "budget": {
                    "vram_mb": s.get("vram_budget_mb", ctl["vram_budget_mb"] if ctl else 0),
                    "kv_cap_mb": s.get("kv_cap_mb", ctl["kv_cap_mb"] if ctl else -1),
                    "max_slots": s.get("max_slots", ctl["max_slots"] if ctl else -1),
                },
                "model": {
                    "id": (ctl or {}).get("report", {}).get("model", {}).get("id", mid)
                    if ctl and ctl.get("report") else mid,
                    "n_ctx": meta.get("n_ctx"),
                    "n_vocab": meta.get("n_vocab"),
                    "n_layer": meta.get("n_layer"),
                },
            }
            if ctl is not None:
                rep = ctl.get("report")
                w["control"] = {
                    "reachable": bool(ctl.get("reachable")),
                    "age_s": ctl.get("age_s"),
                    "error": ctl.get("error", ""),
                }
                if isinstance(rep, dict):
                    w["control"].update({
                        "uptime_s": rep.get("uptime_s"),
                        "inflight": rep.get("inflight"),
                        "rss_bytes": (rep.get("host") or {}).get("rss_bytes"),
                        "devices": rep.get("devices", []),
                        "kv": rep.get("kv", {}),
                        "prefix_cache": rep.get("prefix_cache", {}),
                    })
                    m = rep.get("model") or {}
                    if m.get("id"):
                        w["model"]["id"] = m["id"]
                    for k in ("n_ctx", "n_vocab", "n_layer"):
                        if m.get(k) is not None:
                            w["model"][k] = m[k]
            else:
                w["control"] = {"reachable": False, "error": "no control plane configured"}
            out.append(w)
        return out

    def tools_overview(self) -> dict[str, Any]:
        specs = self.tools.specs()
        counts: dict[str, int] = {}
        for s in specs:
            counts[s.get("source", "?")] = counts.get(s.get("source", "?"), 0) + 1
        return {
            "counts": counts,
            "mcp_servers": {s["name"]: s["status"] for s in self.tools.mcp.status()},
        }

    def overview(self, window_s: int = 300) -> dict[str, Any]:
        health = self.health.value if isinstance(self.health.value, dict) else {}
        status = self.status.value if isinstance(self.status.value, dict) else {}
        return {
            "generated_at": time.time(),
            "router": {
                "url": self.router.base_url,
                "reachable": self.health.fresh(30.0),
                "ready": health.get("ready"),
                "age_s": round(self.health.age(), 3) if self.health.at else None,
                "error": self.health.error,
                "models": status.get("models", health.get("models", {})),
                "device_groups": status.get("device_groups", {}),
            },
            "workers": self.workers(),
            "tools": self.tools_overview(),
            "usage": self.metrics.snapshot(window_s),
        }
