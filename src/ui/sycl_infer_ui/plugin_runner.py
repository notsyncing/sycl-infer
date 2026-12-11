"""Run a Python plugin script, out of process (default) or in process.

The out-of-process mode is what makes a timeout enforceable: the child runs in
its own session, so a hung script is killed as a process group instead of
holding a request forever.  The in-process mode exists for trusted, fast hooks;
it cannot be interrupted.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

from . import plugin_env
from .config import PluginConfig
from .plugin import dispatch as plugin_dispatch

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)


class PluginError(RuntimeError):
    pass


class PluginTimeout(PluginError):
    pass


def build_child_env(extra: dict[str, str] | None = None,
                    plugin: PluginConfig | None = None) -> dict[str, str]:
    """A scrubbed environment: no router/control/UI tokens ever reach a plugin.

    The package root is put on PYTHONPATH so a script can import
    ``sycl_infer_ui.plugin`` in a development checkout as well as an install,
    followed by the roots that make ``import sycl_infer`` work (see
    plugin_env).  An explicit PYTHONPATH from config comes before the
    auto-detected binding so an operator can point a script at another copy.
    """
    allow = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TZ",
             "USER", "LOGNAME", "SHELL")
    env = {k: os.environ[k] for k in allow if k in os.environ}
    env.update(plugin_env.extra_env(plugin))
    if extra:
        env.update(extra)
    pp = env.get("PYTHONPATH", "")
    parts = [_PKG_ROOT]
    if pp:
        parts.extend(pp.split(os.pathsep))
    parts.extend(plugin_env.python_paths(plugin))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in parts if p))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


async def _read_capped(stream: asyncio.StreamReader | None, cap: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    n = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        n += len(chunk)
        if n > cap:
            chunks.append(chunk[: cap - (n - len(chunk))])
            return b"".join(chunks), True
        chunks.append(chunk)
    return b"".join(chunks), False


def _kill(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def run_subprocess(path: str, payload: dict[str, Any], *, timeout_s: float,
                         env: dict[str, str] | None = None, cwd: str | None = None,
                         max_output: int = 1_048_576,
                         plugin: PluginConfig | None = None) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable, path,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
        env=build_child_env(env, plugin),
        cwd=cwd,
    )
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload).encode())
    await proc.stdin.drain()
    proc.stdin.close()

    out_task = asyncio.create_task(_read_capped(proc.stdout, max_output))
    err_task = asyncio.create_task(_read_capped(proc.stderr, 65536))
    try:
        await asyncio.wait_for(proc.wait(), timeout_s)
    except TimeoutError as exc:
        _kill(proc)
        await proc.wait()
        await asyncio.gather(out_task, err_task, return_exceptions=True)
        raise PluginTimeout(f"{path}: timed out after {timeout_s:.1f}s") from exc

    out, out_trunc = await out_task
    err, _ = await err_task
    if out_trunc:
        raise PluginError(f"{path}: output exceeds {max_output} bytes")
    if proc.returncode != 0:
        tail = err.decode("utf-8", "replace")[-2000:]
        raise PluginError(f"{path}: exit {proc.returncode}: {tail}")
    try:
        res = json.loads(out)
    except json.JSONDecodeError as exc:
        tail = err.decode("utf-8", "replace")[-2000:]
        raise PluginError(f"{path}: invalid JSON output ({exc}); stderr: {tail}") from exc
    if not isinstance(res, dict):
        raise PluginError(f"{path}: the protocol output must be an object")
    return res


_modules: dict[str, Any] = {}


def _load_module(path: str) -> Any:
    path = os.path.abspath(path)
    mod = _modules.get(path)
    if mod is None:
        name = "si_ui_plugin_" + str(abs(hash(path)))
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise PluginError(f"cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _modules[path] = mod
    return mod


def run_in_process(path: str, payload: dict[str, Any],
                   plugin: PluginConfig | None = None) -> dict[str, Any]:
    # The in-process script shares this interpreter, so the binding has to be
    # importable here too; appending keeps an installed copy authoritative.
    for p in plugin_env.python_paths(plugin):
        if p not in sys.path:
            sys.path.append(p)
    _load_module(path)
    return plugin_dispatch(payload, script=path)


async def run_plugin(path: str, payload: dict[str, Any], *, mode: str, timeout_s: float,
                     env: dict[str, str] | None = None, cwd: str | None = None,
                     max_output: int = 1_048_576,
                     plugin: PluginConfig | None = None) -> dict[str, Any]:
    if mode == "subprocess":
        return await run_subprocess(path, payload, timeout_s=timeout_s, env=env, cwd=cwd,
                                    max_output=max_output, plugin=plugin)
    if mode == "in_process":
        return run_in_process(path, payload, plugin)
    raise PluginError(f"unknown plugin mode '{mode}'")
