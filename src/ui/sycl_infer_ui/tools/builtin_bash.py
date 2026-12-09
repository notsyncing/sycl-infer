"""Built-in ``bash``: run a command in the UI's workspace.

This is arbitrary code execution by design, so it is off by default, needs an
approval by default, has a timeout and output caps, and runs with a scrubbed
environment (no router/control/MCP/UI tokens).  It is not a sandbox: the
container/OS user is the boundary.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
from typing import Any

from ..config import BashConfig
from ..plugin_runner import build_child_env

SPEC = {
    "name": "bash",
    "description": "Run a bash command in the configured workspace and return its exit code, stdout and stderr.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "the shell command"},
            "cwd": {"type": "string", "description": "working directory, relative to the workspace root"},
            "timeout_s": {"type": "number", "description": "seconds, capped by the server"},
        },
        "required": ["command"],
    },
}


class ToolError(RuntimeError):
    pass


async def _read_capped(stream: asyncio.StreamReader | None, cap: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    out = bytearray()
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return bytes(out), False
        room = cap - len(out)
        if len(chunk) > room:
            out.extend(chunk[:room])
            return bytes(out), True
        out.extend(chunk)


def _kill(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def run(args: dict[str, Any], cfg: BashConfig) -> dict[str, Any]:
    command = str(args.get("command", ""))
    if not command.strip():
        raise ToolError("command is required")
    for pat in cfg.deny_patterns:
        if re.search(pat, command):
            raise ToolError(f"the command matches the deny pattern {pat!r}")
    if cfg.allowed_commands and not any(re.search(p, command) for p in cfg.allowed_commands):
        raise ToolError("the command is not in the allow list")

    root = os.path.realpath(cfg.workdir)
    if not os.path.isdir(root):
        raise ToolError(f"workspace {cfg.workdir} does not exist")
    cwd = os.path.realpath(os.path.join(root, str(args.get("cwd") or ".")))
    if cwd != root and not cwd.startswith(root + os.sep):
        raise ToolError("cwd escapes the workspace root")

    timeout_s = float(args.get("timeout_s") or cfg.timeout_s)
    timeout_s = min(max(timeout_s, 0.1), float(cfg.timeout_s), 300.0)
    cap = cfg.max_output_bytes

    proc = await asyncio.create_subprocess_exec(
        "bash", "-lc", command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env=build_child_env(),
        start_new_session=True,
    )
    out_task = asyncio.create_task(_read_capped(proc.stdout, cap))
    err_task = asyncio.create_task(_read_capped(proc.stderr, cap))
    timed_out = False
    try:
        await asyncio.wait_for(proc.wait(), timeout_s)
    except TimeoutError:
        timed_out = True
        _kill(proc)
        await proc.wait()
    out, out_trunc = await out_task
    err, err_trunc = await err_task

    text_out = out.decode("utf-8", "replace")
    text_err = err.decode("utf-8", "replace")
    if out_trunc:
        text_out += "\n[truncated]"
    if err_trunc:
        text_err += "\n[truncated]"
    head = f"exit_code: {proc.returncode}" + (" (timeout)" if timed_out else "")
    content = f"{head}\n--- stdout ---\n{text_out}\n--- stderr ---\n{text_err}"
    return {"content": content, "is_error": bool(timed_out or (proc.returncode or 0) != 0)}
