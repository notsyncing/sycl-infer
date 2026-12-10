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
