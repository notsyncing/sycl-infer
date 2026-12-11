"""The plugin environment: hook/tool scripts can import the project binding."""

import os

import pytest

from sycl_infer_ui import plugin_env
from sycl_infer_ui.config import PluginConfig
from sycl_infer_ui.plugin_runner import build_child_env, run_in_process, run_subprocess

IMPORT_HOOK = """
import sycl_infer
from sycl_infer import ChatMessage
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def stamp(req, ctx):
    msg = ChatMessage(role="system", content="from " + sycl_infer.__name__)
    req.inject_system(msg.content)

if __name__ == "__main__":
    main()
"""

ENV_TOOL = """
import json, os
from sycl_infer_ui.plugin import tool, main

@tool(name="env", description="read a variable")
def read_env(args, ctx):
    return {"content": json.dumps(os.environ.get(args["name"], ""))}

if __name__ == "__main__":
    main()
"""


def hook_payload():
    return {"protocol": 1, "kind": "hook", "event": "before_request",
            "request": {"messages": [{"role": "user", "content": "hi"}]},
            "context": {"request_id": "r1", "model": "m"}}


def test_python_paths_include_the_configured_root_first(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_env, "sycl_infer_root", lambda: "/auto/root")
    paths = plugin_env.python_paths(PluginConfig(python_path=["/mine"]))
    assert paths == ["/mine", "/auto/root"]


def test_child_env_puts_import_roots_on_pythonpath(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_env, "sycl_infer_root", lambda: "/auto/root")
    env = build_child_env()
    assert "/auto/root" in env["PYTHONPATH"].split(os.pathsep)
    # the UI protocol package stays first
    assert env["PYTHONPATH"].split(os.pathsep)[0].endswith("src/ui")

    env = build_child_env({"PYTHONPATH": "/explicit"},
                          PluginConfig(python_path=["/mine"]))
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts.index("/explicit") < parts.index("/mine") < parts.index("/auto/root")


def test_child_env_propagates_the_native_runtime(monkeypatch):
    monkeypatch.setenv("SYCL_INFER_LIB", "/build/libsycl_infer.so.1")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/intel/oneapi/lib")
    env = build_child_env()
    assert env["SYCL_INFER_LIB"] == "/build/libsycl_infer.so.1"
    assert env["LD_LIBRARY_PATH"] == "/opt/intel/oneapi/lib"
    # ... and the per-script env wins over it
    env = build_child_env({"SYCL_INFER_LIB": "/other/libsycl_infer.so.1"})
    assert env["SYCL_INFER_LIB"] == "/other/libsycl_infer.so.1"


def test_child_env_keeps_secrets_out(monkeypatch):
    monkeypatch.setenv("SYCL_INFER_ROUTER_TOKEN", "secret-token")
    monkeypatch.setenv("MCP_TOKEN", "another")
    env = build_child_env()
    assert "SYCL_INFER_ROUTER_TOKEN" not in env
    assert "MCP_TOKEN" not in env


@pytest.mark.skipif(plugin_env.sycl_infer_root() is None,
                    reason="the sycl_infer package is not available")
async def test_hook_subprocess_imports_sycl_infer(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(IMPORT_HOOK, encoding="utf-8")
    res = await run_subprocess(str(path), hook_payload(), timeout_s=60)
    assert res["ok"] is True
    assert res["request"]["messages"][0]["content"] == "from sycl_infer"


@pytest.mark.skipif(plugin_env.sycl_infer_root() is None,
                    reason="the sycl_infer package is not available")
async def test_tool_subprocess_reads_plugin_env(tmp_path):
    path = tmp_path / "tool.py"
    path.write_text(ENV_TOOL, encoding="utf-8")
    cfg = PluginConfig(env={"MY_PLUGIN_VAR": "configured"})
    res = await run_subprocess(str(path), {"protocol": 1, "kind": "tool", "name": "env",
                                           "arguments": {"name": "MY_PLUGIN_VAR"}},
                               timeout_s=60, plugin=cfg)
    assert res["content"] == '"configured"'


@pytest.mark.skipif(plugin_env.sycl_infer_root() is None,
                    reason="the sycl_infer package is not available")
def test_in_process_hook_imports_sycl_infer(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(IMPORT_HOOK, encoding="utf-8")
    res = run_in_process(str(path), hook_payload())
    assert res["ok"] is True
    assert res["request"]["messages"][0]["content"] == "from sycl_infer"
