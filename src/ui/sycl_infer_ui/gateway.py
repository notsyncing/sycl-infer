"""OpenAI-compatible reverse proxy with usage/timing capture.

The router owns routing, model-id rewriting and the worker error shapes; this
proxy is deliberately transparent: it forwards the request, streams the
response back frame by frame, and reads (but does not reshape) the SSE usage
frame so the dashboard can account for tokens.  The only body edit it makes is
asking the upstream for a usage chunk when the client did not, and dropping
that chunk again before it reaches a client that did not ask for it.

Cancellation is the ASGI version of the router's chain: when the browser goes
away Starlette cancels the response generator, whose ``finally`` closes the
httpx upstream response; the router then sees the closed connection and stops
the worker.

Every request also gets an id here (``ui-N``) that is sent upstream as
``X-Request-Id``.  The worker echoes it as its sequence tag, so the dashboard's
in-flight view can join a request with the scheduler's real prefill progress
(``Metrics.inflight`` + ``Snapshot.inflight``).
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .config import UIConfig
from .hooks import HookManager
from .metrics import InFlight, Metrics, RequestRecord
from .router_client import RouterClient
from .usage import (
    MessageAccumulator,
    SSEFramer,
    StreamTap,
    choices_from_response,
    delta_token_count,
    is_usage_only_frame,
    parse_frame,
    usage_from_object,
)

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
}
DROP_RESPONSE = HOP_BY_HOP | {"content-length", "content-encoding"}


def _response_headers(upstream) -> dict[str, str]:
    """Copy the upstream headers, minus the ones we own.

    CORS is ours: the router and the UI both set it, and keeping the upstream
    copy would emit duplicate ``Access-Control-*`` headers (different casing,
    so a plain dict does not collapse them).
    """
    return {k: v for k, v in upstream.items()
            if k.lower() not in DROP_RESPONSE and not k.lower().startswith("access-control-")}
COMPLETION_PATHS = ("/v1/chat/completions", "/v1/completions")


def _cors(headers: dict[str, str]) -> dict[str, str]:
    headers.setdefault("Access-Control-Allow-Origin", "*")
    headers.setdefault("Access-Control-Allow-Headers", "*")
    headers.setdefault("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
    return headers


def _safe_hook_names(outcome_names: list[str]) -> str:
    return ",".join(quote(n, safe="-_.") for n in outcome_names)


# A response header is the only channel for a non-streamed reply (and for a
# hook's short-circuit), so the diff JSON is base64url encoded and bounded.
MAX_HOOK_DIFF_HEADER = 6144


def _encode_hook_diffs(diffs: list[dict[str, Any]]) -> str | None:
    if not diffs:
        return None
    raw = json.dumps(diffs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_HOOK_DIFF_HEADER:
        # Keep the hook names and the reason; the body diff stays in the log.
        raw = json.dumps(
            [{"name": d.get("name"), "error": d.get("error") or "diff too large for a header"} for d in diffs],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_HOOK_DIFF_HEADER:
            return None
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _sse(event: str, data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class Gateway:
    def __init__(self, cfg: UIConfig, router: RouterClient, metrics: Metrics,
                 hooks: HookManager) -> None:
        self.cfg = cfg
        self.router = router
        self.metrics = metrics
        self.hooks = hooks
        self._ids = itertools.count(1)
        # The id is the join key with the worker's sequence tag, and a worker can
        # outlive this process (a restart, or a second UI in front of the same
        # router), so it must not collide with another UI's.  A per-process
        # nonce makes it unique without coordination.
        self._nonce = uuid.uuid4().hex[:8]

    def _new_id(self) -> str:
        return f"ui-{self._nonce}-{next(self._ids):08d}"

    def _headers(self, request: Request, rid: str = "", *, strip_client: bool = True) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in request.headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP or lk in ("host", "content-length"):
                continue
            if strip_client and lk == "x-ui-client":
                continue
            # The UI's own credentials stop here: the router gets the token
            # the UI holds, never the one the browser showed to the UI.
            if lk in ("authorization", "x-ui-token"):
                continue
            # The UI owns the request id: it is the key that joins this
            # request's in-flight row with the worker's sequence progress, so
            # a client-supplied one is replaced, not forwarded.
            if lk == "x-request-id":
                continue
            out[k] = v
        if rid:
            out["X-Request-Id"] = rid
        if self.cfg.router_token:
            out["Authorization"] = f"Bearer {self.cfg.router_token}"
        return out

    def _url(self, path: str, query: str) -> str:
        return path + (("?" + query) if query else "")

    def _record(self, rec: RequestRecord) -> None:
        self.metrics.record(rec)

    async def handle(self, request: Request, upstream_path: str) -> Response:
        t0 = time.time()
        rid = self._new_id()
        method = request.method
        query = request.url.query
        url = self._url(upstream_path, query)
        headers = self._headers(request, rid)
        source = "chat" if request.headers.get("x-ui-client") == "chat" else "api"
        client_ip = request.client.host if request.client else ""
        xff = request.headers.get("x-forwarded-for", "")
        forwarded_for = xff.split(",")[0].strip() if xff else ""

        body = b""
        obj: dict[str, Any] | None = None
        ct = request.headers.get("content-type", "")
        if method in ("POST", "PUT", "PATCH") and "json" in ct.lower():
            body = await request.body()
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    obj = parsed
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        model = str(obj.get("model", "")) if obj else ""
        # Registered before the first upstream byte and removed when the
        # response is done, so the dashboard can show a request while it is
        # still in prefill (see Metrics.inflight / InFlight).
        self.metrics.begin(InFlight(
            id=rid, t0=t0, model=model or "-", path=upstream_path,
            stream=bool(obj.get("stream")) if obj else False, source=source,
            client_ip=client_ip, forwarded_for=forwarded_for))
        try:
            return await self._dispatch(request, upstream_path, method, url, headers, body, obj,
                                        rid, t0, model, source, client_ip, forwarded_for)
        except BaseException:
            self.metrics.end(rid)
            raise

    async def _dispatch(self, request: Request, path: str, method: str, url: str,
                        headers: dict[str, str], body: bytes, obj: dict[str, Any] | None,
                        rid: str, t0: float, model: str, source: str, client_ip: str,
                        forwarded_for: str) -> Response:
        hook_ms = 0.0
        hook_names: list[str] = []
        hook_diffs: list[dict[str, Any]] = []

        if obj is not None and self.hooks.specs:
            outcome = await self.hooks.run_before_request(
                obj, request_id=rid, model=model, path=path, client=source)
            hook_ms, hook_names, hook_diffs = outcome.ms, outcome.names, outcome.diffs
            if outcome.short is not None:
                status = int(outcome.short.get("status", 200))
                payload = outcome.short.get("body", {})
                self._record(RequestRecord(
                    id=rid, t0=t0, model=model or "-", path=path, stream=False,
                    status=status, duration_ms=(time.time() - t0) * 1000.0,
                    source=source, hook_ms=hook_ms, client_ip=client_ip,
                    forwarded_for=forwarded_for))
                self.metrics.end(rid)
                short_headers = _cors({"X-UI-Request-Id": rid,
                                       "X-UI-Hooks": _safe_hook_names(hook_names)})
                encoded = _encode_hook_diffs(hook_diffs)
                if encoded:
                    short_headers["X-UI-Hook-Diffs"] = encoded
                return JSONResponse(content=payload, status_code=status, headers=short_headers)
            # An in-process hook mutates the parsed body in place, so the
            # rewritten dict can be the *same object* as the one parsed above:
            # an identity check would keep forwarding the pre-hook bytes and
            # silently drop the edit.  Re-serialize whenever hooks were
            # eligible, which is also what the subprocess path effectively did.
            obj = outcome.body
            body = json.dumps(obj, ensure_ascii=False).encode()
            model = str(obj.get("model", model))

        resp_headers = {"X-UI-Request-Id": rid}
        if hook_names:
            resp_headers["X-UI-Hooks"] = _safe_hook_names(hook_names)
        encoded = _encode_hook_diffs(hook_diffs)
        if encoded:
            resp_headers["X-UI-Hook-Diffs"] = encoded
        _cors(resp_headers)

        if path in COMPLETION_PATHS and obj is not None:
            return await self._forward_completion(
                method, url, headers, body, obj, rid, t0, model, source, hook_ms, hook_names,
                hook_diffs, resp_headers, client_ip, forwarded_for)

        content: Any = body if body else (request.stream() if method in ("POST", "PUT", "PATCH") else None)
        return await self._forward_passthrough(
            request, method, url, headers, content, rid, t0, model, source, hook_ms, resp_headers,
            client_ip, forwarded_for)

    async def _forward_passthrough(self, request: Request, method: str, url: str,
                                   headers: dict[str, str], content: Any, rid: str,
                                   t0: float, model: str, source: str, hook_ms: float,
                                   resp_headers: dict[str, str], client_ip: str = "",
                                   forwarded_for: str = "") -> Response:
        client = self.router.http
        try:
            req = client.build_request(
                method, url, headers=headers, content=content,
                timeout=httpx.Timeout(self.cfg.request_timeout_s, connect=10.0))
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            self._record(RequestRecord(id=rid, t0=t0, model=model or "-", path=url,
                                       stream=False, status=502,
                                       duration_ms=(time.time() - t0) * 1000.0,
                                       source=source, hook_ms=hook_ms, error=str(exc),
                                       client_ip=client_ip, forwarded_for=forwarded_for))
            self.metrics.end(rid)
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"the router did not answer: {exc}",
                                   "type": "server_error"}},
                headers=resp_headers)

        out_headers = _response_headers(upstream.headers)
        out_headers.update(resp_headers)
        status = upstream.status_code

        async def gen():
            nonlocal status
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                # The browser went away: neither is an Exception subclass, and
                # both must be re-raised after the bookkeeping.
                status = 499
                raise
            except Exception:
                status = 499
                raise
            finally:
                await upstream.aclose()
                self._record(RequestRecord(
                    id=rid, t0=t0, model=model or "-", path=url, stream=True, status=status,
                    duration_ms=(time.time() - t0) * 1000.0, source=source, hook_ms=hook_ms,
                    client_ip=client_ip, forwarded_for=forwarded_for))
                self.metrics.end(rid)

        return StreamingResponse(gen(), status_code=status, headers=out_headers,
                                 media_type=upstream.headers.get("content-type"))

    async def _forward_completion(self, method: str, url: str, headers: dict[str, str],
                                  body: bytes, obj: dict[str, Any], rid: str, t0: float,
                                  model: str, source: str, hook_ms: float,
                                  hook_names: list[str], hook_diffs: list[dict[str, Any]],
                                  resp_headers: dict[str, str], client_ip: str = "",
                                  forwarded_for: str = "") -> Response:
        stream = bool(obj.get("stream"))
        client_include_usage = False
        so = obj.get("stream_options")
        if isinstance(so, dict):
            client_include_usage = bool(so.get("include_usage"))
        if stream and not client_include_usage:
            if not isinstance(so, dict):
                so = {}
                obj["stream_options"] = so
            so["include_usage"] = True
            body = json.dumps(obj, ensure_ascii=False).encode()

        client = self.router.http
        if not stream:
            try:
                r = await client.request(
                    method, url, headers=headers, content=body,
                    timeout=httpx.Timeout(self.cfg.request_timeout_s, connect=10.0))
            except httpx.HTTPError as exc:
                self._record(RequestRecord(id=rid, t0=t0, model=model or "-", path=url,
                                           stream=False, status=502,
                                           duration_ms=(time.time() - t0) * 1000.0,
                                           source=source, hook_ms=hook_ms, error=str(exc),
                                           client_ip=client_ip, forwarded_for=forwarded_for))
                self.metrics.end(rid)
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"the router did not answer: {exc}",
                                       "type": "server_error"}},
                    headers=resp_headers)
            usage = None
            data: Any = None
            try:
                data = r.json()
                if isinstance(data, dict):
                    usage = usage_from_object(data)
            except ValueError:
                pass
            out_headers = _response_headers(r.headers)
            out_headers.update(resp_headers)
            u = usage or {}
            self._record(RequestRecord(
                id=rid, t0=t0, model=model or "-", path=url, stream=False,
                status=r.status_code, prompt_tokens=u.get("prompt", 0),
                completion_tokens=u.get("completion", 0), cached_tokens=u.get("cached", 0),
                reasoning_tokens=u.get("reasoning", 0),
                duration_ms=(time.time() - t0) * 1000.0, source=source, hook_ms=hook_ms,
                client_ip=client_ip, forwarded_for=forwarded_for))
            self.metrics.end(rid)
            entries = choices_from_response(data)
            first = entries[0] if entries else {
                "finish_reason": "", "text": "",
                "message": {"role": "assistant", "content": ""}}
            self.hooks.spawn_after_response(
                request_id=rid, model=model or "-", path=url, client=source,
                status=r.status_code, usage=u or None, text=first["text"],
                timings={"duration_ms": (time.time() - t0) * 1000.0},
                message=first["message"], finish_reason=first["finish_reason"],
                choices=entries)
            return Response(content=r.content, status_code=r.status_code, headers=out_headers,
                            media_type=r.headers.get("content-type"))

        tap = StreamTap()
        tap.started = time.monotonic()
        req = client.build_request(
            method, url, headers=headers, content=body,
            timeout=httpx.Timeout(self.cfg.request_timeout_s, connect=10.0))
        try:
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            self._record(RequestRecord(id=rid, t0=t0, model=model or "-", path=url,
                                       stream=True, status=502,
                                       duration_ms=(time.time() - t0) * 1000.0,
                                       source=source, hook_ms=hook_ms, error=str(exc),
                                       client_ip=client_ip, forwarded_for=forwarded_for))
            self.metrics.end(rid)
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"the router did not answer: {exc}",
                                   "type": "server_error"}},
                headers=resp_headers)

        out_headers = _response_headers(upstream.headers)
        out_headers.update(resp_headers)
        # A streamed reply carries the per-hook diffs in an SSE frame instead.
        out_headers.pop("X-UI-Hook-Diffs", None)
        status = upstream.status_code
        frames = SSEFramer()
        acc = MessageAccumulator()

        async def gen():
            nonlocal status
            try:
                if hook_diffs:
                    yield _sse("ui-hooks", {"hooks": hook_diffs})
                async for chunk in upstream.aiter_bytes():
                    for raw in frames.feed(chunk):
                        frame = parse_frame(raw)
                        tap.observe(frame)
                        if frame.data is not None and isinstance(frame.data, dict):
                            # Live per-request count for the in-flight table;
                            # the final usage chunk is still the exact one.
                            n_tok = delta_token_count(frame.data)
                            if n_tok:
                                self.metrics.token(rid, n_tok)
                            choices = frame.data.get("choices")
                            if isinstance(choices, list):
                                for c in choices:
                                    if isinstance(c, dict):
                                        acc.observe(c)
                        if not client_include_usage and is_usage_only_frame(frame.data):
                            continue
                        yield raw
                tail = frames.flush()
                if tail:
                    yield tail
            except (asyncio.CancelledError, GeneratorExit):
                # The browser went away: neither is an Exception subclass, and
                # both must be re-raised after the bookkeeping.
                status = 499
                raise
            except Exception:
                status = 499
                raise
            finally:
                await upstream.aclose()
                fin = tap.finalize()
                u = tap.usage or {}
                decode_s = 0.0
                if tap.first_token is not None and tap.last_token is not None and u.get("completion", 0) >= 2 \
                        and tap.text_events >= 2:
                    span = tap.last_token - tap.first_token
                    # A tool-call-only answer arrives in one frame; a ~0 span
                    # would turn into a meaningless multi-million tok/s rate.
                    decode_s = span if span >= 0.02 else 0.0
                rec = RequestRecord(
                    id=rid, t0=t0, model=model or "-", path=url, stream=True, status=status,
                    prompt_tokens=u.get("prompt", 0), completion_tokens=u.get("completion", 0),
                    cached_tokens=u.get("cached", 0), reasoning_tokens=u.get("reasoning", 0),
                    ttft_ms=fin.get("ttft_ms"), duration_ms=(time.time() - t0) * 1000.0,
                    decode_tps=fin.get("decode_tps"), decode_s=decode_s,
                    prefill_tps=fin.get("prefill_tps"),
                    finish_reason=fin.get("finish_reason", ""), source=source,
                    hook_ms=hook_ms, error=tap.error, client_ip=client_ip,
                    forwarded_for=forwarded_for)
                self._record(rec)
                self.metrics.end(rid)
                self.hooks.spawn_after_response(
                    request_id=rid, model=model or "-", path=url, client=source, status=status,
                    usage=u or None, text=acc.text(), timings=fin,
                    message=acc.message(),
                    finish_reason=fin.get("finish_reason") or acc.first().finish_reason,
                    choices=acc.entries())

        return StreamingResponse(gen(), status_code=status, headers=out_headers,
                                 media_type=upstream.headers.get("content-type"))
