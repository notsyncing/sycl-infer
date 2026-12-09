"""SSE framing and the usage/timing tap shared by the gateway and its tests.

Two jobs, deliberately kept as pure functions:

* ``SSEFramer`` turns an arbitrary byte stream into complete SSE frames while
  preserving the raw bytes (the gateway forwards them verbatim).
* ``StreamTap`` reads the frames' JSON and extracts what the metrics need:
  when the first token arrived, when the last one did, the final ``usage``
  object and the finish reason.

The browser has its own copy of the framing rules in ``web/lib/sse.js``; both
are tested against the same shapes (a frame split across chunks, CRLF, a
``data:`` line with JSON, ``[DONE]``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


class SSEFramer:
    def __init__(self) -> None:
        self.buf = b""

    def feed(self, chunk: bytes) -> list[bytes]:
        self.buf += chunk
        out: list[bytes] = []
        while True:
            lf = self.buf.find(b"\n\n")
            crlf = self.buf.find(b"\r\n\r\n")
            if crlf >= 0 and (lf < 0 or crlf <= lf):
                end, delim = crlf, 4
            elif lf >= 0:
                end, delim = lf, 2
            else:
                break
            out.append(self.buf[: end + delim])
            self.buf = self.buf[end + delim :]
        return out

    def flush(self) -> bytes:
        rest = self.buf
        self.buf = b""
        return rest


@dataclass
class Frame:
    raw: bytes
    data: Any = None  # parsed JSON object, None for [DONE]/comments/unparseable
    done: bool = False


def parse_frame(raw: bytes) -> Frame:
    text = raw.decode("utf-8", errors="replace")
    payloads: list[str] = []
    for line in text.splitlines():
        if line.startswith("data:"):
            payloads.append(line[5:].lstrip(" "))
    if not payloads:
        return Frame(raw=raw)
    payload = "\n".join(payloads)
    if payload.strip() == "[DONE]":
        return Frame(raw=raw, done=True)
    try:
        return Frame(raw=raw, data=json.loads(payload))
    except json.JSONDecodeError:
        return Frame(raw=raw)


def _delta_has_text(obj: dict[str, Any]) -> bool:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    for c in choices:
        if not isinstance(c, dict):
            continue
        d = c.get("delta")
        if isinstance(d, dict) and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
            return True
        if c.get("text"):
            return True
    return False


def _delta_has_token(obj: dict[str, Any]) -> bool:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    for c in choices:
        if not isinstance(c, dict):
            continue
        d = c.get("delta")
        if isinstance(d, dict):
            if d.get("content"):
                return True
            if d.get("reasoning_content") or d.get("reasoning"):
                return True
            if d.get("tool_calls"):
                return True
        if c.get("text"):
            return True
    return False


def usage_from_object(obj: dict[str, Any]) -> dict[str, int] | None:
    u = obj.get("usage")
    if not isinstance(u, dict):
        return None
    prompt = int(u.get("prompt_tokens") or 0)
    completion = int(u.get("completion_tokens") or 0)
    cached = 0
    pd = u.get("prompt_tokens_details")
    if isinstance(pd, dict):
        cached = int(pd.get("cached_tokens") or 0)
    else:
        cached = int(u.get("prompt_cache_hit_tokens") or 0)
    reasoning = 0
    cd = u.get("completion_tokens_details")
    if isinstance(cd, dict):
        reasoning = int(cd.get("reasoning_tokens") or 0)
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


def is_usage_only_frame(obj: dict[str, Any] | None) -> bool:
    if not isinstance(obj, dict) or "usage" not in obj:
        return False
    choices = obj.get("choices")
    return choices is None or (isinstance(choices, list) and len(choices) == 0)


@dataclass
class StreamTap:
    """Timing and usage accumulated from one completion stream."""

    started: float = field(default_factory=time.monotonic)
    first_token: float | None = None
    last_token: float | None = None
    usage: dict[str, int] | None = None
    finish_reason: str = ""
    saw_done: bool = False
    error: str = ""
    n_frames: int = 0
    text_events: int = 0

    def observe(self, frame: Frame) -> None:
        now = time.monotonic()
        if frame.done:
            self.saw_done = True
            return
        obj = frame.data
        if not isinstance(obj, dict):
            return
        self.n_frames += 1
        u = usage_from_object(obj)
        if u is not None:
            self.usage = u
        if _delta_has_token(obj):
            if self.first_token is None:
                self.first_token = now
            self.last_token = now
        if _delta_has_text(obj):
            self.text_events += 1
        choices = obj.get("choices")
        if isinstance(choices, list):
            for c in choices:
                if isinstance(c, dict) and c.get("finish_reason"):
                    self.finish_reason = str(c["finish_reason"])
        err = obj.get("error")
        if err:
            self.error = err.get("message", str(err)) if isinstance(err, dict) else str(err)

    def finalize(self) -> dict[str, Any]:
        end = time.monotonic()
        out: dict[str, Any] = {
            "duration_ms": (end - self.started) * 1000.0,
            "finish_reason": self.finish_reason,
        }
        if self.first_token is not None:
            out["ttft_ms"] = (self.first_token - self.started) * 1000.0
        if self.usage is not None:
            out.update(self.usage)
            dec_end = self.last_token if self.last_token is not None else self.first_token
            if self.first_token is not None and dec_end is not None and self.usage["completion"] >= 2 \
                    and self.text_events >= 2:
                secs = dec_end - self.first_token
                if secs >= 0.02:
                    out["decode_tps"] = (self.usage["completion"] - 1) / secs
            if self.first_token is not None and self.usage["prompt"] > 0:
                ttft_s = max(self.first_token - self.started, 1e-6)
                out["prefill_tps"] = self.usage["prompt"] / ttft_s
        return out
