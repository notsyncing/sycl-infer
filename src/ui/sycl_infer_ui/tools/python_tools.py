"""External Python scripts as tools.

A script declares its tools through ``sycl_infer_ui.plugin`` (name,
description, JSON schema) and is executed with the same JSON protocol as a
hook.  Discovery happens once at startup; a script that fails to describe
itself is reported and skipped, it does not take the UI down.
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import PluginConfig, PythonToolConfig
from ..plugin_runner import run_plugin

log = logging.getLogger(__name__)


class ToolError(RuntimeError):
    pass


class PythonToolProvider:
    def __init__(self, configs: list[PythonToolConfig],
                 plugin: PluginConfig | None = None) -> None:
        self.configs = configs
        self.plugin = plugin
        self._tools: dict[str, tuple[PythonToolConfig, dict[str, Any]]] = {}
        self.errors: dict[str, str] = {}

    async def discover(self) -> None:
        self._tools.clear()
        self.errors.clear()
        for cfg in self.configs:
            payload = {"protocol": 1, "kind": "describe"}
            try:
                res = await run_plugin(cfg.path, payload, mode=cfg.mode,
                                       timeout_s=cfg.timeout_s, env=cfg.env, cwd=cfg.cwd,
                                       max_output=cfg.max_output_bytes, plugin=self.plugin)
            except Exception as exc:  # noqa: BLE001 - one bad script is not fatal
                self.errors[cfg.name] = str(exc)
                log.warning("python tool script '%s': %s", cfg.name, exc)
                continue
            tools = res.get("tools")
            if not isinstance(tools, list):
                self.errors[cfg.name] = "describe returned no tools"
                continue
            for spec in tools:
                if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
                    continue
                name = spec["name"]
                if name in self._tools:
                    self.errors[cfg.name] = f"tool name '{name}' is declared twice"
                    continue
                self._tools[name] = (cfg, {
                    "name": name,
                    "description": spec.get("description", ""),
                    "parameters": spec.get("parameters") or {"type": "object", "properties": {}},
                })

    def specs(self) -> list[dict[str, Any]]:
        return [dict(spec) for _, spec in self._tools.values()]

    def names(self) -> list[str]:
        return sorted(self._tools)

    async def execute(self, name: str, args: dict[str, Any], *, request_id: str = "",
                      conversation_id: str = "", call_id: str = "") -> dict[str, Any]:
        entry = self._tools.get(name)
        if entry is None:
            raise ToolError(f"unknown python tool '{name}'")
        cfg, _ = entry
        payload = {
            "protocol": 1,
            "kind": "tool",
            "name": name,
            "arguments": args,
            "context": {"request_id": request_id, "conversation_id": conversation_id,
                        "call_id": call_id},
        }
        res = await run_plugin(cfg.path, payload, mode=cfg.mode, timeout_s=cfg.timeout_s,
                               env=cfg.env, cwd=cfg.cwd, max_output=cfg.max_output_bytes,
                               plugin=self.plugin)
        if not res.get("ok"):
            raise ToolError(str(res.get("error", "the tool failed")))
        out: dict[str, Any] = {"content": str(res.get("content", ""))}
        if res.get("is_error"):
            out["is_error"] = True
        if "structured" in res:
            out["structured"] = res["structured"]
        if isinstance(res.get("attachments"), list):
            out["attachments"] = res["attachments"]
        return out
