from sycl_infer_ui.plugin_runner import run_in_process, run_subprocess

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
