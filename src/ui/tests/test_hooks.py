import json

import pytest

from sycl_infer_ui.config import HookConfig
from sycl_infer_ui.hooks import HookManager, HookRejected

INJECT = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def add(req, ctx):
    req.inject_system("CTX")
    req.messages.append({"role": "user", "content": "extra"})

if __name__ == "__main__":
    main()
"""

SLOW = """
import time
time.sleep(10)
"""

SHORT = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def deny(req, ctx):
    req.short_circuit(403, {"error": {"message": "blocked"}})

if __name__ == "__main__":
    main()
"""

AFTER = """
import json, os
from sycl_infer_ui.plugin import hook, main

@hook("after_response")
def note(resp, ctx):
    with open(os.environ["AFTER_OUT"], "w", encoding="utf-8") as f:
        json.dump(resp, f, ensure_ascii=False)

if __name__ == "__main__":
    main()
"""


def spec(path, **kw):
    return HookConfig(name=kw.pop("name", "h"), path=str(path), timeout_ms=kw.pop("timeout_ms", 5000), **kw)


@pytest.mark.parametrize("mode", ["subprocess", "in_process"])
async def test_refresh_lists_the_script_and_reports_its_declarations(tmp_path, mode):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path, name="inject", mode=mode)])
    listed = hm.describe()
    assert listed[0]["name"] == "inject"
    assert listed[0]["file"]["exists"] is True
    assert listed[0]["file"]["path"] == str(path)
    assert listed[0]["declared"] == {"hooks": [], "tools": []}

    res = await hm.refresh()
    assert res[0]["ok"] is True and res[0]["error"] == ""
    assert res[0]["declared"]["hooks"] == ["before_request"]
    assert hm.describe()[0]["declared"]["hooks"] == ["before_request"]


async def test_refresh_reloads_an_edited_in_process_hook(tmp_path):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path, name="h", mode="in_process")])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["messages"][0]["content"] == "CTX"

    path.write_text(INJECT.replace('"CTX"', '"NEW"'), encoding="utf-8")
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["messages"][0]["content"] == "CTX", "cached module until refreshed"

    await hm.refresh("h")
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["messages"][0]["content"] == "NEW"
    # The reload replaced the registration instead of adding a second one.
    assert len(out.body["messages"]) == 2


async def test_refresh_reports_a_broken_script_and_keeps_the_old_hook(tmp_path):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path, name="h", mode="in_process")])
    await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                path="/v1/chat/completions", client="chat")

    path.write_text("def broken(:\n", encoding="utf-8")
    res = await hm.refresh("h")
    assert res[0]["ok"] is False
    assert "SyntaxError" in res[0]["error"] or "invalid syntax" in res[0]["error"]
    assert hm.describe()[0]["last_error"]
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["messages"][0]["content"] == "CTX"


async def test_refresh_reports_a_missing_file(tmp_path):
    hm = HookManager([spec(tmp_path / "gone.py", name="gone")])
    res = await hm.refresh()
    assert res[0]["ok"] is False
    assert "not found" in res[0]["error"]
    assert hm.describe()[0]["file"]["exists"] is False


async def test_before_request_injection(tmp_path):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path)])
    out = await hm.run_before_request({"messages": [{"role": "user", "content": "q"}]},
                                     request_id="r1", model="m", path="/v1/chat/completions",
                                     client="chat")
    assert out.short is None
    assert out.body["messages"][0] == {"role": "system", "content": "CTX"}
    assert out.body["messages"][-1]["content"] == "extra"
    assert out.names == ["h"]
    assert out.ms >= 0


async def test_timeout_with_continue(tmp_path):
    path = tmp_path / "slow.py"
    path.write_text(SLOW, encoding="utf-8")
    hm = HookManager([spec(path, timeout_ms=150, on_error="continue")])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                     path="/v1/chat/completions", client="api")
    assert out.body == {"messages": []}
    assert any("timed out" in n for n in out.notes)


async def test_timeout_with_reject(tmp_path):
    path = tmp_path / "slow.py"
    path.write_text(SLOW, encoding="utf-8")
    hm = HookManager([spec(path, timeout_ms=150, on_error="reject")])
    with pytest.raises(HookRejected):
        await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                    path="/v1/chat/completions", client="api")


async def test_short_circuit(tmp_path):
    path = tmp_path / "short.py"
    path.write_text(SHORT, encoding="utf-8")
    hm = HookManager([spec(path)])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                     path="/v1/chat/completions", client="api")
    assert out.short["status"] == 403


async def test_model_filter(tmp_path):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path, match_model=["other"])])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                     path="/v1/chat/completions", client="api")
    assert out.body == {"messages": []}
    assert out.names == []


async def test_after_response_sees_the_full_result(tmp_path):
    out_file = tmp_path / "after.json"
    path = tmp_path / "after.py"
    path.write_text(AFTER, encoding="utf-8")
    hm = HookManager([spec(path, name="after", events=["after_response"],
                          env={"AFTER_OUT": str(out_file)})])
    message = {
        "role": "assistant",
        "content": "the answer",
        "reasoning_content": "the thinking",
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":1}"}}],
    }
    hm.spawn_after_response(request_id="r", model="m", path="/v1/chat/completions",
                            client="api", status=200, usage={"prompt": 5},
                            text="the thinkingthe answer", timings={"ttft_ms": 12.5},
                            message=message, finish_reason="tool_calls")
    await hm.wait_pending(15)
    resp = json.loads(out_file.read_text(encoding="utf-8"))
    assert resp["status"] == 200
    assert resp["usage"] == {"prompt": 5}
    assert resp["timings"] == {"ttft_ms": 12.5}
    assert resp["finish_reason"] == "tool_calls"
    assert resp["text"] == "the thinkingthe answer"
    assert resp["content"] == "the answer"
    assert resp["reasoning"] == "the thinking"
    assert resp["tool_calls"][0]["function"]["arguments"] == "{\"q\":1}"
    assert resp["message"] == message


async def test_after_response_text_is_not_truncated(tmp_path):
    out_file = tmp_path / "after.json"
    path = tmp_path / "after.py"
    path.write_text(AFTER, encoding="utf-8")
    hm = HookManager([spec(path, name="after", events=["after_response"],
                          env={"AFTER_OUT": str(out_file)})])
    text = "0123456789" * 10_000  # 100k chars, past the old 64 KiB cap
    hm.spawn_after_response(request_id="r", model="m", path="/v1/chat/completions",
                            client="api", status=200, usage=None, text=text, timings={})
    await hm.wait_pending(15)
    resp = json.loads(out_file.read_text(encoding="utf-8"))
    assert resp["text"] == text
    assert len(resp["text"]) == 100_000


APPEND = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def add(req, ctx):
    req.messages.append({"role": "user", "content": "tail"})

if __name__ == "__main__":
    main()
"""


async def test_each_hook_reports_its_own_incremental_diff(tmp_path):
    first = tmp_path / "inject.py"
    first.write_text(INJECT, encoding="utf-8")
    second = tmp_path / "append.py"
    second.write_text(APPEND, encoding="utf-8")
    hm = HookManager([spec(first, name="inject"), spec(second, name="append")])
    out = await hm.run_before_request(
        {"messages": [{"role": "user", "content": "q"}]},
        request_id="r1", model="m", path="/v1/chat/completions", client="chat")
    assert [d["name"] for d in out.diffs] == ["inject", "append"]
    inject_diff, append_diff = out.diffs[0]["diff"], out.diffs[1]["diff"]
    assert '+  {"role": "system", "content": "CTX"},' in inject_diff
    assert '+  {"role": "user", "content": "extra"},' in inject_diff
    assert "tail" not in inject_diff
    # The second diff is against the first hook's output: the earlier changes
    # are context lines now, and only the new message is added.
    assert '   {"role": "user", "content": "extra"},' in append_diff
    assert '+  {"role": "user", "content": "tail"},' in append_diff
    assert '-  {"role": "user", "content": "q"},' not in append_diff


WRITE_SHARED = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def write(req, ctx):
    key = "req:" + ctx.request_id
    entry = ctx.shared.get(key) or {"count": 0}
    entry["count"] += 1
    ctx.shared[key] = entry
    req.set("shared_seen", dict(ctx.shared))

if __name__ == "__main__":
    main()
"""

READ_SHARED = """
import json, os
from sycl_infer_ui.plugin import hook, main

@hook("after_response")
def read(resp, ctx):
    key = "req:" + ctx.request_id
    with open(os.environ["SHARED_OUT"], "w", encoding="utf-8") as f:
        json.dump({"entry": ctx.shared.get(key), "all": dict(ctx.shared)}, f)
    del ctx.shared[key]

if __name__ == "__main__":
    main()
"""

SECOND_READER = """
import json, os
from sycl_infer_ui.plugin import hook, main

@hook("after_response")
def read(resp, ctx):
    with open(os.environ["SHARED_OUT2"], "w", encoding="utf-8") as f:
        json.dump(dict(ctx.shared), f)

if __name__ == "__main__":
    main()
"""

FAIL_SHARED = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def fail(req, ctx):
    ctx.shared["leak"] = True
    raise RuntimeError("boom")

if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize("mode", ["subprocess", "in_process"])
async def test_scripts_share_state_for_the_process_lifetime(tmp_path, mode, monkeypatch):
    one = tmp_path / "one.json"
    two = tmp_path / "two.json"
    if mode == "in_process":
        # env is a subprocess-only setting; an in-process script reads ours.
        monkeypatch.setenv("SHARED_OUT", str(one))
        monkeypatch.setenv("SHARED_OUT2", str(two))
    writer = tmp_path / "writer.py"
    writer.write_text(WRITE_SHARED, encoding="utf-8")
    reader = tmp_path / "reader.py"
    reader.write_text(READ_SHARED, encoding="utf-8")
    second = tmp_path / "second.py"
    second.write_text(SECOND_READER, encoding="utf-8")
    hm = HookManager([
        spec(writer, name="write", mode=mode),
        spec(reader, name="read", events=["after_response"], mode=mode,
             env={"SHARED_OUT": str(one)}),
        spec(second, name="second", events=["after_response"], mode=mode,
             env={"SHARED_OUT2": str(two)}),
    ])
    # Two requests update the same entry: the second sees the first's write.
    out = await hm.run_before_request({"messages": []}, request_id="r1", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["shared_seen"] == {"req:r1": {"count": 1}}
    out = await hm.run_before_request({"messages": []}, request_id="r1", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.body["shared_seen"] == {"req:r1": {"count": 2}}
    hm.spawn_after_response(request_id="r1", model="m", path="/v1/chat/completions",
                            client="chat", status=200, usage=None, text="hi", timings={})
    await hm.wait_pending(30)
    first = json.loads(one.read_text(encoding="utf-8"))
    assert first["entry"] == {"count": 2}
    assert first["all"] == {"req:r1": {"count": 2}}
    # The reader deleted the entry; the next after_response hook sees it gone.
    assert json.loads(two.read_text(encoding="utf-8")) == {}


async def test_a_failed_hook_commits_nothing(tmp_path):
    path = tmp_path / "fail.py"
    path.write_text(FAIL_SHARED, encoding="utf-8")
    hm = HookManager([spec(path, on_error="continue")])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert any("boom" in n for n in out.notes)
    assert hm.shared.snapshot() == {}


async def test_an_oversized_shared_write_fails_the_hook(tmp_path):
    path = tmp_path / "big.py"
    path.write_text(
        'from sycl_infer_ui.plugin import hook, main\n'
        '@hook("before_request")\n'
        'def big(req, ctx):\n'
        '    ctx.shared["big"] = "x" * (1048576 + 1)\n'
        'if __name__ == "__main__":\n'
        '    main()\n', encoding="utf-8")
    hm = HookManager([spec(path, mode="in_process", on_error="continue")])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert any("shared state would be" in n for n in out.notes)
    assert hm.shared.snapshot() == {}


async def test_a_hook_that_changes_nothing_has_no_diff(tmp_path):
    noop = tmp_path / "noop.py"
    noop.write_text(
        'from sycl_infer_ui.plugin import hook, main\n'
        '@hook("before_request")\n'
        'def noop(req, ctx):\n'
        '    ctx.log("looked")\n'
        'if __name__ == "__main__":\n'
        '    main()\n', encoding="utf-8")
    hm = HookManager([spec(noop, name="noop")])
    out = await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                      path="/v1/chat/completions", client="chat")
    assert out.diffs == []


async def test_a_missing_file_refresh_keeps_the_declared_events(tmp_path):
    path = tmp_path / "inject.py"
    path.write_text(INJECT, encoding="utf-8")
    hm = HookManager([spec(path, name="h", mode="in_process")])
    await hm.run_before_request({"messages": []}, request_id="r", model="m",
                                path="/v1/chat/completions", client="chat")
    assert hm.describe()[0]["declared"]["hooks"] == ["before_request"]

    path.unlink()
    res = await hm.refresh("h")
    assert res[0]["ok"] is False and "not found" in res[0]["error"]
    # The module is still loaded and serving: its declarations are not masked.
    assert hm.describe()[0]["declared"]["hooks"] == ["before_request"]
