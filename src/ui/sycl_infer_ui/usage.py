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


def delta_token_count(obj: dict[str, Any]) -> int:
    """How many choices in this frame carry a token delta.

    One SSE frame is normally one token for one choice; ``n > 1`` streams
    interleave choices, and a frame may carry several.  The gateway uses this
    for the live "generated tokens" count of an in-flight request (the final
    usage chunk remains the exact number).
    """
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return 0
    n = 0
    for c in choices:
        if not isinstance(c, dict):
            continue
        d = c.get("delta")
        if isinstance(d, dict):
            if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                n += 1
            elif d.get("tool_calls"):
                n += 1
        elif c.get("text"):
            n += 1
    return n


def _delta_has_token(obj: dict[str, Any]) -> bool:
    return delta_token_count(obj) > 0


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


@dataclass
class ChoiceAccumulator:
    """One choice's text, thinking and tool calls from streaming deltas.

    The gateway forwards frames verbatim, so this is the only reader of their
    content: ``content`` and ``reasoning`` keep emission order, and a streamed
    tool call is merged by index because it arrives as fragments (the name once,
    the arguments incrementally).
    """

    content: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    # Everything the model emitted as text, in stream order.
    text_parts: list[str] = field(default_factory=list)
    tool_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    finish_reason: str = ""

    def observe(self, choice: dict[str, Any]) -> None:
        if choice.get("finish_reason"):
            self.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            # /v1/completions streams carry "text" instead of a delta.
            text = choice.get("text")
            if isinstance(text, str) and text:
                self.content.append(text)
                self.text_parts.append(text)
            return
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            self.content.append(piece)
            self.text_parts.append(piece)
        thought = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(thought, str) and thought:
            self.reasoning.append(thought)
            self.text_parts.append(thought)
        for call in delta.get("tool_calls") or []:
            if isinstance(call, dict):
                self._merge_tool_call(call)
        legacy = delta.get("function_call")
        if isinstance(legacy, dict):
            self._merge_tool_call({"type": "function", "function": legacy})

    def _merge_tool_call(self, call: dict[str, Any]) -> None:
        index = call.get("index")
        index = int(index) if isinstance(index, (int, float)) else len(self.tool_calls)
        slot = self.tool_calls.setdefault(
            index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if call.get("id"):
            slot["id"] = str(call["id"])
        if call.get("type"):
            slot["type"] = str(call["type"])
        fn = call.get("function")
        if isinstance(fn, dict):
            if fn.get("name"):
                slot["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["function"]["arguments"] += str(fn["arguments"])

    def text(self) -> str:
        """The response as text, in emission order (thinking then answer)."""
        return "".join(self.text_parts)

    def message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content)}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        if self.tool_calls:
            msg["tool_calls"] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        return msg


@dataclass
class MessageAccumulator:
    """All choices of one streamed completion, keyed by their index.

    ``n > 1`` streams interleave choices, each delta naming its own index, so a
    single merged buffer would silently splice samples together.
    """

    choices: dict[int, ChoiceAccumulator] = field(default_factory=dict)

    def observe(self, choice: dict[str, Any]) -> None:
        index = choice.get("index")
        index = int(index) if isinstance(index, (int, float)) else 0
        self.choices.setdefault(index, ChoiceAccumulator()).observe(choice)

    def first(self) -> ChoiceAccumulator:
        if 0 in self.choices:
            return self.choices[0]
        return self.choices[min(self.choices)] if self.choices else ChoiceAccumulator()

    def text(self) -> str:
        return self.first().text()

    def message(self) -> dict[str, Any]:
        return self.first().message()

    def entries(self) -> list[dict[str, Any]]:
        """One hook-facing record per choice, in index order."""
        return [{"index": i, "finish_reason": c.finish_reason,
                 "text": c.text(), "message": c.message()}
                for i, c in sorted(self.choices.items())]


def _message_from_choice(choice: dict[str, Any]) -> dict[str, Any]:
    msg = choice.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        out: dict[str, Any] = {"role": str(msg.get("role") or "assistant"),
                              "content": "" if content is None else content}
        thought = msg.get("reasoning_content") or msg.get("reasoning")
        if thought:
            out["reasoning_content"] = str(thought)
        calls = msg.get("tool_calls")
        if isinstance(calls, list) and calls:
            out["tool_calls"] = calls
        elif isinstance(msg.get("function_call"), dict):
            out["tool_calls"] = [{"id": "", "type": "function",
                                  "function": msg["function_call"]}]
        return out
    text = choice.get("text")
    if isinstance(text, str):
        return {"role": "assistant", "content": text}
    return {"role": "assistant", "content": ""}


def choices_from_response(obj: Any) -> list[dict[str, Any]]:
    """One hook-facing record per choice of a non-streamed completion body."""
    choices = obj.get("choices") if isinstance(obj, dict) else None
    if not isinstance(choices, list):
        return []
    out: list[dict[str, Any]] = []
    for i, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        index = choice.get("index")
        index = int(index) if isinstance(index, (int, float)) else i
        message = _message_from_choice(choice)
        out.append({"index": index,
                    "finish_reason": str(choice.get("finish_reason") or ""),
                    "text": message_text(message),
                    "message": message})
    return out


def message_from_response(obj: Any) -> dict[str, Any]:
    """The first choice's assistant message of a non-streamed completion body."""
    entries = choices_from_response(obj)
    return entries[0]["message"] if entries else {"role": "assistant", "content": ""}


def message_text(message: dict[str, Any]) -> str:
    """Reasoning then content, matching the streamed text order."""
    thought = str(message.get("reasoning_content") or "")
    content = message.get("content")
    return thought + (content if isinstance(content, str) else "")
