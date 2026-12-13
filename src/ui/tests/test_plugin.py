import pytest

from sycl_infer_ui.plugin_runner import refresh_in_process, run_in_process, run_subprocess

HOOK = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def add(req, ctx):
    req.inject_system("INJECTED")
    req.set("temperature", 0.25)

if __name__ == "__main__":
    main()
"""

TOOL = """
from sycl_infer_ui.plugin import tool, main

@tool(name="echo_tool", description="echo x", parameters={"type": "object", "properties": {"x": {"type": "string"}}})
def echo(args, ctx):
    return {"content": "got " + args.get("x", "")}

if __name__ == "__main__":
    main()
"""


def hook_payload():
    return {"protocol": 1, "kind": "hook", "event": "before_request",
            "request": {"messages": [{"role": "user", "content": "hi"}]},
            "context": {"request_id": "r1", "model": "m"}}


SHARED = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def edit(req, ctx):
    ctx.shared["count"] = ctx.shared.get("count", 0) + 1
    ctx.shared.update({"who": "writer"})
    del ctx.shared["drop"]
    req.set("seen", dict(ctx.shared))

if __name__ == "__main__":
    main()
"""


def shared_payload():
    return {"protocol": 1, "kind": "hook", "event": "before_request",
            "request": {"messages": []},
            "context": {"request_id": "r1", "model": "m",
                        "shared": {"count": 4, "drop": True}}}


def test_shared_view_records_ordered_mutations(tmp_path):
    path = tmp_path / "shared.py"
    path.write_text(SHARED, encoding="utf-8")
    res = run_in_process(str(path), shared_payload())
    assert res["ok"] is True
    # The view behaves like a dict of the snapshot plus this script's edits.
    assert res["request"]["seen"] == {"count": 5, "who": "writer"}
    assert res["shared"] == [
        {"op": "set", "key": "count", "value": 5},
        {"op": "set", "key": "who", "value": "writer"},
        {"op": "delete", "key": "drop"},
    ]


async def test_shared_view_is_identical_in_a_subprocess(tmp_path):
    path = tmp_path / "shared.py"
    path.write_text(SHARED, encoding="utf-8")
    res = await run_subprocess(str(path), shared_payload(), timeout_s=10)
    assert res["request"]["seen"] == {"count": 5, "who": "writer"}
    assert res["shared"] == [
        {"op": "set", "key": "count", "value": 5},
        {"op": "set", "key": "who", "value": "writer"},
        {"op": "delete", "key": "drop"},
    ]


def test_no_shared_field_when_nothing_changed(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(HOOK, encoding="utf-8")
    res = run_in_process(str(path), hook_payload())
    assert "shared" not in res


def test_after_response_shared_mutations(tmp_path):
    path = tmp_path / "after.py"
    path.write_text(
        'from sycl_infer_ui.plugin import hook, main\n'
        '@hook("after_response")\n'
        'def note(resp, ctx):\n'
        '    ctx.shared["seen"] = resp["status"]\n'
        'if __name__ == "__main__":\n'
        '    main()\n', encoding="utf-8")
    payload = {"protocol": 1, "kind": "hook", "event": "after_response",
               "response": {"status": 200}, "context": {"request_id": "r1"}}
    res = run_in_process(str(path), payload)
    assert res["shared"] == [{"op": "set", "key": "seen", "value": 200}]


async def test_hook_subprocess(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(HOOK, encoding="utf-8")
    res = await run_subprocess(str(path), hook_payload(), timeout_s=10)
    assert res["ok"] is True
    body = res["request"]
    assert body["messages"][0] == {"role": "system", "content": "INJECTED"}
    assert body["temperature"] == 0.25


async def test_tool_describe_and_call(tmp_path):
    path = tmp_path / "tool.py"
    path.write_text(TOOL, encoding="utf-8")
    desc = await run_subprocess(str(path), {"protocol": 1, "kind": "describe"}, timeout_s=10)
    assert [t["name"] for t in desc["tools"]] == ["echo_tool"]
    assert desc["tools"][0]["parameters"]["properties"]["x"]["type"] == "string"

    res = await run_subprocess(str(path), {"protocol": 1, "kind": "tool", "name": "echo_tool",
                                           "arguments": {"x": "abc"}}, timeout_s=10)
    assert res["ok"] is True
    assert res["content"] == "got abc"


async def test_in_process_uses_the_scripts_own_registry(tmp_path):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text(TOOL.replace("echo_tool", "tool_a"), encoding="utf-8")
    b.write_text(TOOL.replace("echo_tool", "tool_b"), encoding="utf-8")
    ra = run_in_process(str(a), {"protocol": 1, "kind": "tool", "name": "tool_a", "arguments": {"x": "1"}})
    rb = run_in_process(str(b), {"protocol": 1, "kind": "tool", "name": "tool_b", "arguments": {"x": "2"}})
    assert ra["content"] == "got 1"
    assert rb["content"] == "got 2"
    # a script must not see the other's declarations
    assert run_in_process(str(a), {"protocol": 1, "kind": "tool", "name": "tool_b", "arguments": {}})["ok"] is False


REFRESH = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def add(req, ctx):
    req.messages.append({{"role": "user", "content": "{marker}"}})

if __name__ == "__main__":
    main()
"""


def _markers(res):
    return [m["content"] for m in res["request"]["messages"] if m["content"] != "hi"]


def test_refresh_reloads_an_in_process_script_exactly_once(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(REFRESH.format(marker="v1"), encoding="utf-8")
    first = run_in_process(str(path), hook_payload())
    assert _markers(first) == ["v1"]

    # Rewrite with the same size and force the source mtime back to what the
    # .pyc recorded: Python's bytecode validity check compares exactly that
    # pair, so without dropping the cache the reload would run the old code.
    import importlib.util
    import os
    import struct

    pyc = importlib.util.cache_from_source(str(path))
    if not os.path.exists(pyc):
        pytest.skip("bytecode cache is disabled in this environment")
    with open(pyc, "rb") as f:
        header = f.read(16)
    mtime, size = struct.unpack("<II", header[8:16])
    path.write_text(REFRESH.format(marker="v2"), encoding="utf-8")
    assert size == path.stat().st_size
    os.utime(path, (mtime, mtime))

    cached = run_in_process(str(path), hook_payload())
    assert _markers(cached) == ["v1"], "an edit is invisible until the module is refreshed"

    desc = refresh_in_process(str(path))
    assert [h["event"] for h in desc["hooks"]] == ["before_request"]
    after = run_in_process(str(path), hook_payload())
    # Exactly one registration survives the reload; a duplicated decorator
    # entry would append the marker twice.
    assert _markers(after) == ["v2"]


def test_a_broken_refresh_keeps_the_running_script(tmp_path):
    path = tmp_path / "hook.py"
    path.write_text(REFRESH.format(marker="good"), encoding="utf-8")
    assert _markers(run_in_process(str(path), hook_payload())) == ["good"]

    path.write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        refresh_in_process(str(path))
    # The old module and its registry entries are restored: the hook still runs.
    assert _markers(run_in_process(str(path), hook_payload())) == ["good"]


def test_describe_of_an_unloaded_script_imports_nothing(tmp_path):
    from sycl_infer_ui.plugin_runner import describe_in_process

    path = tmp_path / "never.py"
    path.write_text("raise RuntimeError('must not run')\n", encoding="utf-8")
    assert describe_in_process(str(path)) is None
