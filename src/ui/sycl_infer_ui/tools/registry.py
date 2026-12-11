"""One tool registry over the three providers: builtin, Python scripts, MCP."""

from __future__ import annotations

import time
from typing import Any

from ..config import UIConfig
from . import builtin_bash, builtin_curl
from .mcp_tools import MCPManager
from .python_tools import PythonToolProvider


class ToolError(RuntimeError):
    pass


class ToolRegistry:
    def __init__(self, cfg: UIConfig, mcp: MCPManager) -> None:
        self.cfg = cfg
        self.mcp = mcp
        self.python = PythonToolProvider(cfg.python_tools, cfg.plugin)
        self._approval: dict[str, str] = {}

    async def start(self) -> None:
        await self.python.discover()
        self._approval = {}
        if self.cfg.curl.enabled:
            self._approval["curl"] = self.cfg.curl.approval
        if self.cfg.bash.enabled:
            self._approval["bash"] = self.cfg.bash.approval
        for spec in self.python.specs():
            self._approval[spec["name"]] = "ask"
        for spec in self.mcp.specs():
            self._approval[spec["name"]] = "ask"

    def specs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.cfg.curl.enabled:
            out.append({**builtin_curl.SPEC, "source": "builtin",
                        "approval": self.cfg.curl.approval, "enabled": True})
        if self.cfg.bash.enabled:
            out.append({**builtin_bash.SPEC, "source": "builtin",
                        "approval": self.cfg.bash.approval, "enabled": True})
        for spec in self.python.specs():
            out.append({**spec, "source": "python",
                        "approval": self._approval.get(spec["name"], "ask"), "enabled": True})
        for spec in self.mcp.specs():
            out.append({**spec, "approval": self._approval.get(spec["name"], "ask"),
                        "enabled": True})
        return out

    def get(self, name: str) -> dict[str, Any] | None:
        for spec in self.specs():
            if spec["name"] == name:
                return spec
        return None

    async def execute(self, name: str, args: dict[str, Any], *, request_id: str = "",
                      conversation_id: str = "", call_id: str = "") -> dict[str, Any]:
        spec = self.get(name)
        if spec is None:
            raise ToolError(f"unknown tool '{name}'")
        approval = spec.get("approval", "ask")
        if approval == "deny":
            raise ToolError(f"tool '{name}' is denied by the server configuration")
        t0 = time.monotonic()
        if name == "curl":
            res = await builtin_curl.run(
                args, allow_private=self.cfg.curl.allow_private or self.cfg.allow_private_network)
        elif name == "bash":
            res = await builtin_bash.run(args, self.cfg.bash)
        elif name in self.python.names():
            res = await self.python.execute(name, args, request_id=request_id,
                                           conversation_id=conversation_id, call_id=call_id)
        else:
            res = await self.mcp.call(name, args)
        res = dict(res)
        res["duration_ms"] = (time.monotonic() - t0) * 1000.0
        res.setdefault("is_error", False)
        return res

    async def close(self) -> None:
        await self.mcp.close()
