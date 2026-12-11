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
