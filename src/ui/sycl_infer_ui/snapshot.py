"""Merge the router's view, the workers' control reports and the UI ledger."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .control import WorkerPoller
from .gateway import COMPLETION_PATHS
from .hooks import HookManager
from .metrics import Metrics
from .router_client import LastGood, RouterClient
from .tools.registry import ToolRegistry


def _worker_sequence_row(s: dict[str, Any], worker: str, model: str) -> dict[str, Any]:
    """One scheduler sequence from a worker's control report, as a table row.

    ``external`` marks a request that did not come through this UI (the worker
    is shared): its source address is simply not known here.
    """
    prompt = max(0, int(s.get("prompt_tokens") or 0))
    done = max(0, min(int(s.get("prefill_done") or 0), prompt)) if prompt else 0
    phase = str(s.get("phase") or "running")
    pct = 1.0 if phase == "decode" else (done / prompt if prompt else None)
    return {
        "id": f"worker-{worker}-{int(s.get('id') or 0)}",
        "t0": None,
        "elapsed_ms": float(s.get("age_ms") or 0.0),
        "age_ms": float(s.get("age_ms") or 0.0),
        "model": model,
        "path": "",
        "stream": False,
        "source": "worker",
        "client_ip": "",
        "forwarded_for": "",
        "completion_tokens": int(s.get("generated") or 0),
        "first_token_ms": None,
        "phase": phase,
        "prompt_tokens": prompt,
        "prefill_done": done,
        "prefill_pct": pct,
        "generated": int(s.get("generated") or 0),
        "cached_tokens": int(s.get("cached") or 0),
        "worker": worker,
        "worker_sequences": 1,
        "external": True,
    }


def _merge_one(row: dict[str, Any], mine: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach one UI request's worker sequences (n choices share the tag)."""
    row = dict(row)
    row["age_ms"] = row.get("elapsed_ms") or 0.0
    row["external"] = False
    row["worker_sequences"] = len(mine)
    row["generated"] = row.get("completion_tokens") or 0
    row["prompt_tokens"] = 0
    row["prefill_done"] = 0
    row["prefill_pct"] = None
    row["cached_tokens"] = 0
    row["worker"] = ""
    if not mine:
        # No worker sequence (yet): a direct-path request has none by design,
        # so before the first token all that is known is "still waiting".
        row["phase"] = "decode" if row.get("first_token_ms") is not None else (
            "pending" if row.get("path") in COMPLETION_PATHS else "forwarding")
        return row
    prompts = [max(0, int(s.get("prompt_tokens") or 0)) for s in mine]
    dones = [max(0, int(s.get("prefill_done") or 0)) for s in mine]
    phases = [str(s.get("phase") or "") for s in mine]
    phase = ("prefill" if "prefill" in phases else
             "decode" if "decode" in phases else
             "waiting" if "waiting" in phases else "running")
    total = sum(prompts)
    row["prompt_tokens"] = max(prompts)
    # A choice that is already decoding has finished its prefill; counting it as
    # done keeps a still-waiting sibling from being reported as 100%.
    done = sum(p if ph == "decode" else d for p, d, ph in zip(prompts, dones, phases))
    row["prefill_pct"] = min(1.0, done / total) if total else None
    if row["prefill_pct"] is not None:
        row["prefill_done"] = round(row["prefill_pct"] * row["prompt_tokens"])
    # The worker count is exact but a poll old; the SSE count is live.  Show
    # whichever is further along.
    row["generated"] = max(sum(max(0, int(s.get("generated") or 0)) for s in mine),
                          int(row.get("completion_tokens") or 0))
    row["cached_tokens"] = max(max(0, int(s.get("cached") or 0)) for s in mine)
    row["phase"] = phase
    row["worker"] = str(mine[0].get("worker") or "")
    return row


def merge_inflight(rows: list[dict[str, Any]],
                   sequences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join the UI's in-flight requests with the workers' sequence progress.

    The join key is the request id the gateway assigned and sent upstream as
    ``X-Request-Id``; the worker echoes it back as the sequence tag.  A worker
    sequence with no matching UI request is a request from another client and
    is listed as ``external`` (no source address available here).
    """
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for s in sequences:
        tag = str(s.get("tag") or "")
        if tag:
            by_tag.setdefault(tag, []).append(s)
    row_tags = {str(r.get("id") or "") for r in rows}
    out: list[dict[str, Any]] = [_merge_one(r, by_tag.get(str(r.get("id") or ""), [])) for r in rows]
    for s in sequences:
        tag = str(s.get("tag") or "")
        if tag and tag in row_tags:
            continue
        out.append(_worker_sequence_row(s, str(s.get("worker") or ""), str(s.get("model") or "")))
    return out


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

    def worker_sequences(self) -> list[dict[str, Any]]:
        """Every live scheduler sequence the workers' control planes report."""
        out: list[dict[str, Any]] = []
        for c in self.poller.snapshot():
            # The poller keeps the last report when a worker stops answering;
            # its sequences are frozen, not live, so do not present them as
            # in progress (the worker may be gone or restarting).
            if not c.get("reachable"):
                continue
            rep = c.get("report")
            if not isinstance(rep, dict):
                continue
            seqs = rep.get("sequences")
            if not isinstance(seqs, list):
                continue
            model = (rep.get("model") or {}).get("id") or c["id"]
            for s in seqs:
                if isinstance(s, dict):
                    out.append({**s, "worker": c["id"], "model": model})
        return out

    def inflight(self) -> list[dict[str, Any]]:
        """Requests in progress now: the UI's own, enriched with worker progress."""
        return merge_inflight(self.metrics.inflight(), self.worker_sequences())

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
