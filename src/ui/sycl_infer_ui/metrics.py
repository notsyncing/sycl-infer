"""The request/token ledger behind the dashboard.

Everything here is fed by the gateway (one record per proxied request) and read
by ``/ui/api/overview`` and ``/ui/api/usage``.  Cumulative counters answer
"since when", the bounded ring answers "in the last N minutes" and powers the
charts; both are kept per model as well.

The live registry (``InFlight``) answers "now": the gateway adds a request when
it starts proxying and removes it when the response is done, and the dashboard
joins it with the workers' own sequence progress.  It is state of this process,
not part of the persisted ledger.

The rates are token-weighted, never an arithmetic mean of per-request rates:
a 10-token request at 5 tok/s must not weigh as much as a 10k-token one.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RequestRecord:
    id: str
    t0: float
    model: str
    path: str
    stream: bool
    status: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_ms: float | None = None
    duration_ms: float = 0.0
    decode_tps: float | None = None
    decode_s: float = 0.0
    prefill_tps: float | None = None
    finish_reason: str = ""
    source: str = "api"
    hook_ms: float = 0.0
    error: str = ""
    # The peer address (and the proxy's X-Forwarded-For, when one is in front)
    # the request came from.  The worker is behind the router and never sees
    # this, so the gateway is the only place that can record it.
    client_ip: str = ""
    forwarded_for: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> RequestRecord:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in obj.items() if k in known})


@dataclass
class InFlight:
    """One request the UI is currently carrying (between accept and done).

    Mutable on purpose: the gateway updates the live completion count as SSE
    frames arrive.  ``t0`` is wall-clock so it lines up with RequestRecord.
    """

    id: str
    t0: float
    model: str
    path: str
    stream: bool
    source: str = "api"
    client_ip: str = ""
    forwarded_for: str = ""
    completion_tokens: int = 0
    first_token_at: float | None = None

    def to_json(self, now: float) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_ms"] = max(0.0, (now - self.t0) * 1000.0)
        d["first_token_ms"] = (None if self.first_token_at is None
                               else max(0.0, (self.first_token_at - self.t0) * 1000.0))
        return d


def _empty() -> dict[str, float]:
    return {
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "errors": 0,
        "cancelled": 0,
        "ttft_ms_sum": 0.0,
        "ttft_n": 0,
        "ttft_prompt_tokens": 0,
        "decode_tokens": 0,
        "decode_s": 0.0,
        "duration_ms_sum": 0.0,
        "hook_ms_sum": 0.0,
    }


def _add(acc: dict[str, float], r: RequestRecord) -> None:
    acc["requests"] += 1
    acc["prompt_tokens"] += r.prompt_tokens
    acc["completion_tokens"] += r.completion_tokens
    acc["cached_tokens"] += r.cached_tokens
    acc["reasoning_tokens"] += r.reasoning_tokens
    if r.status >= 400 or r.error:
        acc["errors"] += 1
    if r.status == 499:
        acc["cancelled"] += 1
    if r.ttft_ms is not None:
        acc["ttft_ms_sum"] += r.ttft_ms
        acc["ttft_n"] += 1
        acc["ttft_prompt_tokens"] += r.prompt_tokens
    if r.decode_s > 0 and r.completion_tokens >= 2:
        acc["decode_tokens"] += r.completion_tokens - 1
        acc["decode_s"] += r.decode_s
    acc["duration_ms_sum"] += r.duration_ms
    acc["hook_ms_sum"] += r.hook_ms


def _summary(acc: dict[str, float]) -> dict[str, Any]:
    prompt = acc["prompt_tokens"]
    requests = acc["requests"]
    out: dict[str, Any] = {
        "requests": int(requests),
        "prompt_tokens": int(prompt),
        "completion_tokens": int(acc["completion_tokens"]),
        "cached_tokens": int(acc["cached_tokens"]),
        "reasoning_tokens": int(acc["reasoning_tokens"]),
        "cache_hit_rate": (acc["cached_tokens"] / prompt) if prompt > 0 else None,
        "errors": int(acc["errors"]),
        "cancelled": int(acc["cancelled"]),
        "error_rate": (acc["errors"] / requests) if requests > 0 else None,
        "avg_ttft_ms": (acc["ttft_ms_sum"] / acc["ttft_n"]) if acc["ttft_n"] > 0 else None,
        "avg_decode_tps": (acc["decode_tokens"] / acc["decode_s"]) if acc["decode_s"] > 0 else None,
        "avg_prefill_tps": (acc["ttft_prompt_tokens"] / (acc["ttft_ms_sum"] / 1000.0))
        if acc["ttft_ms_sum"] > 0 else None,
        "avg_duration_ms": (acc["duration_ms_sum"] / requests) if requests > 0 else None,
        "avg_hook_ms": (acc["hook_ms_sum"] / requests) if requests > 0 else None,
    }
    return out


@dataclass
class Metrics:
    ring_size: int = 2048
    since: float = field(default_factory=time.time)
    _lifetime: dict[str, float] = field(default_factory=_empty)
    _per_model: dict[str, dict[str, float]] = field(default_factory=dict)
    _inflight: dict[str, InFlight] = field(default_factory=dict)
    _ring: deque[RequestRecord] = field(init=False)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._ring = deque(maxlen=self.ring_size)
        self._lock = threading.Lock()

    def record(self, r: RequestRecord) -> None:
        with self._lock:
            self._ring.append(r)
            _add(self._lifetime, r)
            _add(self._per_model.setdefault(r.model or "-", _empty()), r)

    # ---- live requests -----------------------------------------------------
    # The gateway registers a request when it starts proxying and removes it
    # when the response (including a streamed one) is finished.  This is not
    # part of the persisted ledger: it is state of this process, gone with it.

    def begin(self, r: InFlight) -> None:
        with self._lock:
            self._inflight[r.id] = r

    def token(self, request_id: str, n: int = 1) -> None:
        now = time.time()
        with self._lock:
            r = self._inflight.get(request_id)
            if r is None:
                return
            r.completion_tokens += n
            if r.first_token_at is None:
                r.first_token_at = now

    def end(self, request_id: str) -> None:
        with self._lock:
            self._inflight.pop(request_id, None)

    def inflight(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            rows = list(self._inflight.values())
        return sorted((r.to_json(now) for r in rows), key=lambda r: r["t0"])

    def _window_records(self, seconds: int | None) -> list[RequestRecord]:
        if seconds is None:
            return list(self._ring)
        cutoff = time.time() - seconds
        return [r for r in self._ring if r.t0 >= cutoff]

    def summary(self, seconds: int | None = None) -> dict[str, Any]:
        with self._lock:
            if seconds is None:
                return _summary(self._lifetime)
            acc = _empty()
            for r in self._window_records(seconds):
                _add(acc, r)
            return _summary(acc)

    def per_model(self, seconds: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if seconds is None:
                items = [(k, _summary(v)) for k, v in self._per_model.items()]
            else:
                grouped: dict[str, dict[str, float]] = {}
                for r in self._window_records(seconds):
                    key = r.model or "-"
                    _add(grouped.setdefault(key, _empty()), r)
                items = [(k, _summary(v)) for k, v in grouped.items()]
        out = []
        for name, s in sorted(items):
            s = dict(s)
            s["model"] = name
            out.append(s)
        return out

    def series(self, seconds: int = 300, bucket_s: int = 10) -> list[dict[str, Any]]:
        bucket_s = max(1, int(bucket_s))
        with self._lock:
            recs = self._window_records(seconds)
            buckets: dict[int, dict[str, float]] = {}
            for r in recs:
                b = int(r.t0 // bucket_s) * bucket_s
                acc = buckets.setdefault(b, {"requests": 0, "prompt_tokens": 0,
                                            "completion_tokens": 0, "cached_tokens": 0,
                                            "errors": 0})
                acc["requests"] += 1
                acc["prompt_tokens"] += r.prompt_tokens
                acc["completion_tokens"] += r.completion_tokens
                acc["cached_tokens"] += r.cached_tokens
                if r.status >= 400 or r.error:
                    acc["errors"] += 1
        return [{"t": t, **{k: int(v) for k, v in v.items()}} for t, v in sorted(buckets.items())]

    def recent(self, limit: int = 100, model: str = "", status: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            recs = list(self._ring)
        out = []
        for r in reversed(recs):
            if model and r.model != model:
                continue
            if status is not None and r.status != status:
                continue
            out.append(r.to_json())
            if len(out) >= limit:
                break
        return out

    def get(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            for r in reversed(self._ring):
                if r.id == request_id:
                    return r.to_json()
        return None

    def reset(self) -> None:
        with self._lock:
            self.since = time.time()
            self._lifetime = _empty()
            self._per_model.clear()
            self._ring.clear()

    def snapshot(self, seconds: int = 300) -> dict[str, Any]:
        with self._lock:
            since = self.since
        return {
            "scope": "ui_gateway",
            "since": since,
            "lifetime": self.summary(None),
            "window": {"seconds": seconds, **self.summary(seconds)},
            "per_model": self.per_model(seconds),
        }

    def save(self, path: str) -> None:
        with self._lock:
            doc = {
                "version": 1,
                "since": self.since,
                "lifetime": self._lifetime,
                "per_model": self._per_model,
                "ring": [r.to_json() for r in self._ring],
            }
        tmp = path + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)
        os.replace(tmp, path)

    def load(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(doc, dict) or doc.get("version") != 1:
            return False
        with self._lock:
            self.since = float(doc.get("since", time.time()))
            life = doc.get("lifetime")
            if isinstance(life, dict):
                base = _empty()
                base.update({k: v for k, v in life.items() if k in base})
                self._lifetime = base
            pm = doc.get("per_model")
            if isinstance(pm, dict):
                self._per_model = {
                    k: {**(_empty()), **{kk: vv for kk, vv in v.items() if kk in _empty()}}
                    for k, v in pm.items() if isinstance(v, dict)
                }
            ring = doc.get("ring")
            if isinstance(ring, list):
                for obj in ring:
                    if isinstance(obj, dict):
                        try:
                            self._ring.append(RequestRecord.from_json(obj))
                        except TypeError:
                            pass
        return True
