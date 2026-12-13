"""The standard interface for Python hooks and tools.

A script imports this helper, declares what it provides with decorators, and
ends with ``main()``::

    from sycl_infer_ui.plugin import hook, tool, main

    @hook("before_request")
    def inject(req, ctx):
        req.inject_system("Today is ...")

    @tool(name="word_count", description="...", parameters={...})
    def word_count(args, ctx):
        return {"content": str(len(args["text"].split()))}

    if __name__ == "__main__":
        main()

``main()`` speaks the JSON-over-stdio protocol (see docs/design/28-web-ui.md
§5.10): one JSON object on stdin, one on stdout.  The same module can also be
imported in-process; the registry is keyed by the script's own path so two
scripts loaded into one process do not see each other's declarations.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import traceback
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

PROTOCOL_VERSION = 1


@dataclass
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]


_HOOKS: dict[str, dict[str, list[Callable[..., Any]]]] = {}
_TOOLS: dict[str, dict[str, ToolDef]] = {}


def _owner_file(depth: int = 2) -> str:
    frame = inspect.stack()[depth].frame
    return os.path.abspath(frame.f_globals.get("__file__", ""))


def hook(event: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        owner = _owner_file()
        _HOOKS.setdefault(owner, {}).setdefault(event, []).append(fn)
        return fn
    return deco


def tool(name: str, description: str = "", parameters: dict[str, Any] | None = None) -> Callable[..., Any]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        owner = _owner_file()
        _TOOLS.setdefault(owner, {})[name] = ToolDef(
            name=name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            fn=fn,
        )
        return fn
    return deco


def reset(script: str | None = None) -> None:
    """Drop one script's declarations, or every script's when None.

    Re-executing a module runs its decorators again; without this the same
    event would hold the old function *and* the new one and the hook would run
    twice per request after a refresh.
    """
    if script is None:
        _HOOKS.clear()
        _TOOLS.clear()
        return
    owner = os.path.abspath(script)
    _HOOKS.pop(owner, None)
    _TOOLS.pop(owner, None)


def registry_snapshot(script: str) -> tuple[dict[str, list[Callable[..., Any]]],
                                           dict[str, ToolDef]]:
    """A copy of one script's declarations, restorable after a failed reload."""
    owner = os.path.abspath(script)
    hooks = {event: list(fns) for event, fns in _HOOKS.get(owner, {}).items()}
    return hooks, dict(_TOOLS.get(owner, {}))


def registry_restore(script: str, snapshot: tuple[dict[str, list[Callable[..., Any]]],
                                                  dict[str, ToolDef]]) -> None:
    owner = os.path.abspath(script)
    hooks, tools = snapshot
    if hooks:
        _HOOKS[owner] = hooks
    else:
        _HOOKS.pop(owner, None)
    if tools:
        _TOOLS[owner] = tools
    else:
        _TOOLS.pop(owner, None)


class RequestView:
    """A mutable view over the OpenAI request body, with the common edits."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.short: dict[str, Any] | None = None

    @property
    def messages(self) -> list[dict[str, Any]]:
        msgs = self.body.get("messages")
        if not isinstance(msgs, list):
            msgs = []
            self.body["messages"] = msgs
        return msgs

    def inject_system(self, text: str, position: str = "first") -> None:
        msg = {"role": "system", "content": text}
        msgs = self.messages
        if position == "first":
            msgs.insert(0, msg)
        elif position == "last":
            # Immediately before the final user turn, so the instruction stays
            # context rather than becoming an assistant turn.
            idx = len(msgs)
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "user":
                    idx = i
                    break
            msgs.insert(idx, msg)
        else:
            raise ValueError("position must be 'first' or 'last'")

    def inject_message(self, message: dict[str, Any], index: int | None = None) -> None:
        msgs = self.messages
        if index is None:
            msgs.append(message)
        else:
            msgs.insert(index, message)

    def add_tool(self, spec: dict[str, Any]) -> None:
        tools = self.body.setdefault("tools", [])
        if isinstance(tools, list):
            tools.append({"type": "function", "function": spec})

    def set(self, key: str, value: Any) -> None:
        self.body[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.body.get(key, default)

    def short_circuit(self, status: int, body: Any) -> None:
        self.short = {"status": int(status), "body": body,
                      "content_type": "application/json"}


class SharedView(MutableMapping[str, Any]):
    """One hook script's view of the cross-script shared store.

    Reads see the snapshot the UI sent with this invocation; writes are
    recorded as ordered mutations and committed by the UI after the script
    returns.  A script never sees another script's partial edits, and a
    script that fails commits nothing.
    """

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(data or {})
        self.ops: list[dict[str, Any]] = []

    def __getitem__(self, key: str) -> Any:
        return self._data[str(key)]

    def __setitem__(self, key: str, value: Any) -> None:
        key = str(key)
        self._data[key] = value
        self.ops.append({"op": "set", "key": key, "value": value})

    def __delitem__(self, key: str) -> None:
        key = str(key)
        del self._data[key]
        self.ops.append({"op": "delete", "key": key})

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        self._data.clear()
        self.ops.append({"op": "clear"})

    def detach(self) -> list[dict[str, Any]]:
        """The recorded mutations, resetting the record."""
        ops, self.ops = self.ops, []
        return ops


class _Context:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.notes: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name in self._data:
            return self._data[name]
        raise AttributeError(name)

    @property
    def env(self) -> dict[str, str]:
        env = self._data.get("env")
        return env if isinstance(env, dict) else {}

    def now(self) -> datetime:
        return datetime.now(UTC)

    def log(self, message: str) -> None:
        self.notes.append(str(message))


class HookContext(_Context):
    """A hook's context: ``_Context`` plus the cross-script shared store."""

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__(data)
        shared = data.get("shared")
        self.shared = SharedView(shared if isinstance(shared, dict) else {})


ToolContext = _Context


def _normalize_tool_result(res: Any) -> dict[str, Any]:
    if isinstance(res, str):
        return {"content": res}
    if isinstance(res, dict) and ("content" in res or "structured" in res):
        out = {"content": res.get("content", "")}
        if "structured" in res:
            out["structured"] = res["structured"]
        if res.get("is_error"):
            out["is_error"] = True
        if res.get("attachments"):
            out["attachments"] = res["attachments"]
        return out
    return {"content": json.dumps(res, ensure_ascii=False, default=str)}


def _hook_result(ctx: HookContext, **fields: Any) -> dict[str, Any]:
    out = {"protocol": PROTOCOL_VERSION, "ok": True, **fields, "notes": ctx.notes}
    ops = ctx.shared.detach()
    if ops:
        out["shared"] = ops
    return out


def dispatch(payload: dict[str, Any], script: str | None = None) -> dict[str, Any]:
    """Handle one protocol message.  ``script`` selects the script's own
    registry entries when several scripts share a process."""
    if script is None:
        script = os.path.abspath(sys.modules.get("__main__").__file__)  # type: ignore[union-attr]
    else:
        script = os.path.abspath(script)

    kind = payload.get("kind")
    if kind == "describe":
        hooks = sorted(_HOOKS.get(script, {}).keys())
        tools = list(_TOOLS.get(script, {}).values())
        return {
            "protocol": PROTOCOL_VERSION,
            "hooks": [{"event": h} for h in hooks],
            "tools": [{"name": t.name, "description": t.description,
                       "parameters": t.parameters} for t in tools],
        }

    if kind == "hook":
        event = payload.get("event", "")
        ctx = HookContext(payload.get("context") or {})
        if event == "after_response":
            # The first argument is the finished response, not a request:
            # text/content/reasoning/tool_calls/message plus usage and timings.
            resp = payload.get("response") or {}
            for fn in _HOOKS.get(script, {}).get(event, []):
                fn(resp, ctx)
            return _hook_result(ctx)
        req = RequestView(payload.get("request") or {})
        for fn in _HOOKS.get(script, {}).get(event, []):
            res = fn(req, ctx)
            if isinstance(res, dict):
                req.body = res
        if req.short is not None:
            return _hook_result(ctx, short_circuit=req.short)
        return _hook_result(ctx, request=req.body)

    if kind == "tool":
        name = payload.get("name", "")
        td = _TOOLS.get(script, {}).get(name)
        if td is None:
            return {"protocol": PROTOCOL_VERSION, "ok": False,
                    "error": f"unknown tool '{name}' in {script}"}
        ctx = _Context(payload.get("context") or {})
        res = td.fn(payload.get("arguments") or {}, ctx)
        out = _normalize_tool_result(res)
        return {"protocol": PROTOCOL_VERSION, "ok": True, **out, "notes": ctx.notes}

    return {"protocol": PROTOCOL_VERSION, "ok": False, "error": f"unknown kind '{kind}'"}


def main() -> None:
    try:
        raw = sys.stdin.buffer.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise TypeError("the protocol payload must be an object")
        out = dispatch(payload)
    except Exception as exc:  # noqa: BLE001 - the protocol always answers
        out = {"protocol": PROTOCOL_VERSION, "ok": False,
               "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc(limit=5)}
    sys.stdout.write(json.dumps(out, ensure_ascii=False, default=str))
    sys.stdout.flush()
