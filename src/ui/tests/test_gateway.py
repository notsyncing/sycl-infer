import asyncio
import json

import httpx
from starlette.requests import Request

from sycl_infer_ui.config import HookConfig, UIConfig
from sycl_infer_ui.gateway import Gateway
from sycl_infer_ui.hooks import HookManager
from sycl_infer_ui.metrics import Metrics
from sycl_infer_ui.router_client import RouterClient


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for c in self.chunks:
            yield c


class SlowChunks(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        await asyncio.sleep(30)
        yield b"data: [DONE]\n\n"


def make_request(body: bytes, path="/v1/chat/completions", headers: dict[str, str] | None = None):
    hdrs = {"content-type": "application/json", "content-length": str(len(body))}
    for k, v in (headers or {}).items():
        hdrs[k.lower()] = v
    header_list = [(k.encode(), v.encode()) for k, v in hdrs.items()]
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": b"", "headers": header_list,
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 9090),
    }
    return Request(scope, receive)


async def read_response(res):
    if hasattr(res, "body_iterator"):
        out = bytearray()
        async for chunk in res.body_iterator:
            out.extend(chunk.encode() if isinstance(chunk, str) else chunk)
        return bytes(out)
    return res.body


def stream_frames(with_usage=True):
    frames = [
        b'data: {"choices":[{"delta":{"reasoning_content":"why"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"llo"},"finish_reason":"stop"}]}\n\n',
    ]
    if with_usage:
        frames.append(
            b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,'
            b'"prompt_tokens_details":{"cached_tokens":4}}}\n\n')
    frames.append(b"data: [DONE]\n\n")
    return frames


async def test_non_stream_usage_is_recorded():
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "choices": [],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                                   "prompt_tokens_details": {"cached_tokens": 4}}})

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    metrics = Metrics()
    gw = Gateway(UIConfig(), client, metrics, HookManager([]))
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[]}'), "/v1/chat/completions")
        body = await read_response(res)
        assert json.loads(body)["id"] == "x"
        r = metrics.recent(1)[0]
        assert (r["prompt_tokens"], r["completion_tokens"], r["cached_tokens"]) == (10, 5, 4)
        assert r["status"] == 200
    finally:
        await client.close()


async def test_stream_forces_usage_upstream_and_suppresses_it_downstream():
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Chunks(stream_frames()))

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    metrics = Metrics()
    gw = Gateway(UIConfig(), client, metrics, HookManager([]))
    try:
        req = make_request(b'{"model":"m","messages":[],"stream":true}')
        res = await gw.handle(req, "/v1/chat/completions")
        out = (await read_response(res)).decode()
        upstream = json.loads(seen[0].content)
        assert upstream["stream_options"]["include_usage"] is True
        assert '"usage"' not in out
        r = metrics.recent(1)[0]
        assert (r["prompt_tokens"], r["completion_tokens"], r["cached_tokens"]) == (10, 2, 4)
        assert r["ttft_ms"] is not None
        # The mock stream is instant, so the decode span is below the guard and
        # the rate is deliberately absent rather than millions of tok/s.
        assert r["decode_tps"] is None
    finally:
        await client.close()


async def test_stream_keeps_usage_when_the_client_asked():
    async def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Chunks(stream_frames()))

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    gw = Gateway(UIConfig(), client, Metrics(), HookManager([]))
    try:
        req = make_request(b'{"model":"m","messages":[],"stream":true,'
                           b'"stream_options":{"include_usage":true}}')
        out = (await read_response(await gw.handle(req, "/v1/chat/completions"))).decode()
        assert '"usage"' in out
    finally:
        await client.close()


HOOK = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def inject(req, ctx):
    req.inject_system("FROM-HOOK")

if __name__ == "__main__":
    main()
"""


async def test_client_disconnect_is_recorded_as_cancelled():
    async def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=SlowChunks())

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    metrics = Metrics()
    gw = Gateway(UIConfig(), client, metrics, HookManager([]))
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[],"stream":true}'),
                              "/v1/chat/completions")
        it = res.body_iterator
        first = await anext(it)
        assert b'"content":"a"' in first
        await it.aclose()  # what Starlette does when the client goes away
        r = metrics.recent(1)[0]
        assert r["status"] == 499
    finally:
        await client.close()


async def test_ui_credentials_are_not_forwarded_and_router_token_is():
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "choices": [],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    cfg = UIConfig(router_token="router-secret")
    gw = Gateway(cfg, client, Metrics(), HookManager([]))
    try:
        req = make_request(b'{"model":"m","messages":[]}',
                           headers={"authorization": "Bearer ui-secret", "x-ui-token": "ui-secret"})
        await read_response(await gw.handle(req, "/v1/chat/completions"))
        h = seen[0].headers
        assert h["authorization"] == "Bearer router-secret"  # the UI's own token is gone
        assert "x-ui-token" not in h
    finally:
        await client.close()


async def test_hook_rewrites_the_request_and_is_reported(tmp_path):
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "choices": [],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    script = tmp_path / "hook.py"
    script.write_text(HOOK, encoding="utf-8")
    hooks = HookManager([HookConfig(name="inject", path=str(script))])
    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    gw = Gateway(UIConfig(), client, Metrics(), hooks)
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[]}'), "/v1/chat/completions")
        await read_response(res)
        upstream = json.loads(seen[0].content)
        assert upstream["messages"][0] == {"role": "system", "content": "FROM-HOOK"}
        assert "inject" in res.headers["X-UI-Hooks"]
    finally:
        await client.close()


HOOK_INJECT = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def inject(req, ctx):
    req.inject_system("CTX")

if __name__ == "__main__":
    main()
"""


def hook_spec(path):
    return HookConfig(name="inject", path=str(path), timeout_ms=5000)


async def test_stream_prepends_one_meta_frame_per_hook(tmp_path):
    script = tmp_path / "inject.py"
    script.write_text(HOOK_INJECT, encoding="utf-8")

    async def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Chunks(stream_frames()))

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    hm = HookManager([hook_spec(script)])
    gw = Gateway(UIConfig(), client, Metrics(), hm)
    try:
        req = make_request(b'{"model":"m","messages":[{"role":"user","content":"q"}],"stream":true}')
        res = await gw.handle(req, "/v1/chat/completions")
        out = (await read_response(res)).decode()
        first = out.split("\n\n")[0]
        assert first.startswith("event: ui-hooks")
        hooks = json.loads(first.split("data: ", 1)[1])["hooks"]
        assert [h["name"] for h in hooks] == ["inject"]
        assert '+  {"role": "system", "content": "CTX"},' in hooks[0]["diff"]
        # The upstream frames still follow unchanged.
        assert "data: {\"choices\"" in out
    finally:
        await client.close()


async def test_non_stream_reports_the_hook_diff_in_a_header(tmp_path):
    script = tmp_path / "inject.py"
    script.write_text(HOOK_INJECT, encoding="utf-8")

    async def handler(request):
        return httpx.Response(200, json={"id": "x", "choices": []})

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    hm = HookManager([hook_spec(script)])
    gw = Gateway(UIConfig(), client, Metrics(), hm)
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[]}'), "/v1/chat/completions")
        encoded = res.headers["x-ui-hook-diffs"]
        import base64
        hooks = json.loads(base64.urlsafe_b64decode(encoded))
        assert hooks[0]["name"] == "inject"
        assert "CTX" in hooks[0]["diff"]
        assert res.headers["x-ui-hooks"] == "inject"
    finally:
        await client.close()


AFTER_RESPONSE = """
import json, os
from sycl_infer_ui.plugin import hook, main

@hook("after_response")
def note(resp, ctx):
    with open(os.environ["AFTER_OUT"], "w", encoding="utf-8") as f:
        json.dump(resp, f, ensure_ascii=False)

if __name__ == "__main__":
    main()
"""


def after_spec(path, out_file):
    return HookConfig(name="after", path=str(path), events=["after_response"],
                      timeout_ms=5000, env={"AFTER_OUT": str(out_file)})


async def test_after_response_gets_the_full_streamed_message(tmp_path):
    out_file = tmp_path / "after.json"
    script = tmp_path / "after.py"
    script.write_text(AFTER_RESPONSE, encoding="utf-8")
    frames = [
        b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"call"}}]}\n\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",'
        b'"function":{"name":"lookup","arguments":"{\\"q\\":"}}]}}]}\n\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}\n\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    async def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Chunks(frames))

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    hm = HookManager([after_spec(script, out_file)])
    gw = Gateway(UIConfig(), client, Metrics(), hm)
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[],"stream":true}'),
                              "/v1/chat/completions")
        await read_response(res)
        await hm.wait_pending(15)
    finally:
        await client.close()
    resp = json.loads(out_file.read_text(encoding="utf-8"))
    assert resp["status"] == 200
    assert resp["finish_reason"] == "tool_calls"
    assert resp["text"] == "think call"
    assert resp["content"] == "call"
    assert resp["reasoning"] == "think "
    assert resp["tool_calls"] == [{"id": "call_1", "type": "function",
                                  "function": {"name": "lookup", "arguments": "{\"q\":1}"}}]
    assert resp["message"] == {"role": "assistant", "content": "call",
                               "reasoning_content": "think ",
                               "tool_calls": resp["tool_calls"]}


async def test_after_response_gets_a_non_streamed_message(tmp_path):
    out_file = tmp_path / "after.json"
    script = tmp_path / "after.py"
    script.write_text(AFTER_RESPONSE, encoding="utf-8")
    body = {
        "id": "x",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "hmm",
                "tool_calls": [{"id": "call_2", "type": "function",
                                "function": {"name": "f", "arguments": "{}"}}],
            },
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }

    async def handler(request):
        return httpx.Response(200, json=body)

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    hm = HookManager([after_spec(script, out_file)])
    gw = Gateway(UIConfig(), client, Metrics(), hm)
    try:
        res = await gw.handle(make_request(b'{"model":"m","messages":[]}'), "/v1/chat/completions")
        await read_response(res)
        await hm.wait_pending(15)
    finally:
        await client.close()
    resp = json.loads(out_file.read_text(encoding="utf-8"))
    assert resp["status"] == 200
    assert resp["finish_reason"] == "tool_calls"
    assert resp["text"] == "hmmanswer"
    assert resp["content"] == "answer"
    assert resp["reasoning"] == "hmm"
    assert resp["tool_calls"][0]["id"] == "call_2"
    assert resp["message"]["content"] == "answer"


async def test_an_in_process_hook_rewrite_reaches_the_upstream(tmp_path):
    # The in-process hook mutates the parsed request dict in place.  The
    # gateway must re-serialize after hooks ran: an identity check on the body
    # would keep forwarding the pre-hook bytes and silently drop the edit.
    path = tmp_path / "hook.py"
    path.write_text(
        'from sycl_infer_ui.plugin import hook, main\n'
        '@hook("before_request")\n'
        'def add(req, ctx):\n'
        '    req.messages.append({"role": "user", "content": "from-hook"})\n'
        'if __name__ == "__main__":\n'
        '    main()\n', encoding="utf-8")
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "choices": [], "usage": {}})

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    hm = HookManager([HookConfig(name="h", path=str(path), mode="in_process")])
    gw = Gateway(UIConfig(), client, Metrics(), hm)
    try:
        req = make_request(b'{"model":"m","messages":[{"role":"user","content":"q"}]}')
        await gw.handle(req, "/v1/chat/completions")
        upstream = json.loads(seen[0].content)
        assert upstream["messages"] == [
            {"role": "user", "content": "q"},
            {"role": "user", "content": "from-hook"},
        ]
    finally:
        await client.close()


class GatedChunks(httpx.AsyncByteStream):
    def __init__(self):
        self.gate = asyncio.Event()

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        await self.gate.wait()
        yield b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
        yield b"data: [DONE]\n\n"


async def test_inflight_is_live_tagged_upstream_and_cleared():
    seen = []
    chunks = GatedChunks()

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=chunks)

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    metrics = Metrics()
    gw = Gateway(UIConfig(), client, metrics, HookManager([]))
    try:
        req = make_request(b'{"model":"m","messages":[],"stream":true}',
                           headers={"x-forwarded-for": "203.0.113.9, 10.0.0.1"})
        res = await gw.handle(req, "/v1/chat/completions")
        it = res.body_iterator
        await anext(it)
        live = metrics.inflight()
        assert len(live) == 1
        row = live[0]
        assert row["client_ip"] == "127.0.0.1"
        assert row["forwarded_for"] == "203.0.113.9"
        assert row["completion_tokens"] == 1
        assert row["model"] == "m"
        # The UI owns the id and sends it upstream: it is the join key with the
        # worker's sequence progress.
        assert seen[0].headers["x-request-id"] == row["id"]
        chunks.gate.set()
        await read_response(res)
        assert metrics.inflight() == []
        rec = metrics.recent(1)[0]
        assert rec["client_ip"] == "127.0.0.1"
        assert rec["forwarded_for"] == "203.0.113.9"
    finally:
        await client.close()


async def test_a_client_request_id_is_replaced_not_forwarded():
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "x", "choices": [], "usage": {}})

    client = RouterClient("http://router", transport=httpx.MockTransport(handler))
    gw = Gateway(UIConfig(), client, Metrics(), HookManager([]))
    try:
        req = make_request(b'{"model":"m","messages":[]}', headers={"x-request-id": "spoofed"})
        await read_response(await gw.handle(req, "/v1/chat/completions"))
        assert seen[0].headers["x-request-id"].startswith("ui-")
    finally:
        await client.close()


async def test_request_ids_are_unique_per_gateway_instance():
    # The id is the join key with the worker's sequence tag, and a worker can
    # outlive one UI process: two instances must not emit the same id.
    ca = RouterClient("http://router")
    cb = RouterClient("http://router")
    try:
        a = Gateway(UIConfig(), ca, Metrics(), HookManager([]))
        b = Gateway(UIConfig(), cb, Metrics(), HookManager([]))
        assert a._new_id() != b._new_id()
    finally:
        await ca.close()
        await cb.close()
