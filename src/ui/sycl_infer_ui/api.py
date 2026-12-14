"""HTTP routes for the UI API, the chat gateway and the /v1 proxy."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .config import UIConfig

router = APIRouter()


def _state(request: Request) -> Any:
    return request.app.state.ui


def _check_token(cfg: UIConfig, request: Request) -> None:
    if not cfg.ui_token:
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.lower().startswith("bearer ") else request.headers.get("x-ui-token", "")
    if not hmac.compare_digest(token, cfg.ui_token):
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")


async def require_auth(request: Request) -> None:
    _check_token(_state(request).cfg, request)


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    st = _state(request)
    return {"status": "ok", "router_reachable": st.snapshot.health.fresh(30.0)}


@router.get("/ui/api/config", dependencies=[])
async def ui_config(request: Request) -> dict[str, Any]:
    st = _state(request)
    await require_auth(request)
    workers = st.snapshot.workers()
    return {
        "version": st.version,
        "router_url": st.cfg.router_url,
        "listen": f"{st.cfg.listen_host}:{st.cfg.listen_port}",
        "models": [w["id"] for w in workers],
        "control_plane": any(w.get("control", {}).get("reachable") for w in workers),
        "v1_proxy": st.cfg.v1_proxy,
        "requires_token": bool(st.cfg.ui_token),
        "tools": st.snapshot.tools_overview(),
    }


@router.get("/ui/api/overview")
async def overview(request: Request, window: int = Query(300, ge=10, le=86400)) -> dict[str, Any]:
    await require_auth(request)
    return _state(request).snapshot.overview(window)


@router.get("/ui/api/models")
async def models(request: Request) -> list[dict[str, Any]]:
    await require_auth(request)
    return _state(request).snapshot.workers()


@router.get("/ui/api/usage")
async def usage(request: Request, window: int = Query(300, ge=10, le=86400),
                bucket: int = Query(10, ge=1, le=3600)) -> dict[str, Any]:
    await require_auth(request)
    m = _state(request).metrics
    return {
        "window": {"seconds": window, "summary": m.summary(window)},
        "lifetime": m.summary(None),
        "per_model": m.per_model(window),
        "series": m.series(window, bucket),
    }


@router.get("/ui/api/requests")
async def requests(request: Request, limit: int = Query(100, ge=1, le=1000),
                   model: str = "", status: int | None = None) -> list[dict[str, Any]]:
    await require_auth(request)
    return _state(request).metrics.recent(limit, model, status)


@router.get("/ui/api/inflight")
async def inflight(request: Request) -> list[dict[str, Any]]:
    """Requests in progress now, joined with the workers' sequence progress."""
    await require_auth(request)
    return _state(request).snapshot.inflight()


@router.get("/ui/api/requests/{request_id}")
async def request_one(request: Request, request_id: str) -> dict[str, Any]:
    await require_auth(request)
    rec = _state(request).metrics.get(request_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="request not found")
    return rec


@router.get("/ui/api/worker/{worker_id}")
async def worker_one(request: Request, worker_id: str) -> dict[str, Any]:
    await require_auth(request)
    for w in _state(request).snapshot.workers():
        if w["id"] == worker_id:
            return w
    raise HTTPException(status_code=404, detail="worker not found")


@router.get("/ui/api/tools")
async def tools(request: Request) -> list[dict[str, Any]]:
    await require_auth(request)
    return _state(request).tools.specs()


class ToolExecBody(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    conversation_id: str = ""
    call_id: str = ""


@router.post("/ui/api/tools/exec")
async def tool_exec(request: Request, body: ToolExecBody) -> dict[str, Any]:
    await require_auth(request)
    st = _state(request)
    spec = st.tools.get(body.name)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"unknown tool '{body.name}'")
    if spec.get("approval") == "deny":
        raise HTTPException(status_code=403, detail=f"tool '{body.name}' is denied")
    try:
        res = await st.tools.execute(body.name, body.arguments,
                                     request_id=st.next_request_id(),
                                     conversation_id=body.conversation_id,
                                     call_id=body.call_id)
        return res
    except Exception as exc:  # noqa: BLE001 - the conversation continues with the error
        return {"content": f"tool error: {exc}", "is_error": True}


@router.get("/ui/api/mcp")
async def mcp(request: Request) -> dict[str, Any]:
    await require_auth(request)
    st = _state(request)
    return {"servers": st.mcp.status(), "tools": st.mcp.specs()}


@router.get("/ui/api/hooks")
async def hooks(request: Request) -> list[dict[str, Any]]:
    await require_auth(request)
    return _state(request).hooks.describe()


class HookRefreshBody(BaseModel):
    # Empty refreshes every configured script.
    name: str = ""


@router.post("/ui/api/hooks/refresh")
async def hooks_refresh(request: Request, body: HookRefreshBody | None = None) -> dict[str, Any]:
    await require_auth(request)
    name = body.name if body is not None else ""
    st = _state(request)
    if name and not any(h.name == name for h in st.hooks.specs):
        raise HTTPException(status_code=404, detail=f"unknown hook '{name}'")
    results = await st.hooks.refresh(name)
    return {"results": results, "ok": all(r.get("ok") for r in results)}


@router.post("/ui/api/metrics/reset")
async def metrics_reset(request: Request) -> dict[str, bool]:
    await require_auth(request)
    _state(request).metrics.reset()
    return {"ok": True}


@router.post("/ui/api/chat/completions")
async def ui_chat(request: Request) -> Response:
    await require_auth(request)
    return await _state(request).gateway.handle(request, "/v1/chat/completions")


@router.options("/v1/{rest:path}")
async def v1_options(rest: str) -> Response:
    return Response(status_code=204, headers={
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "*",
        "Access-Control-Allow-Methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS",
    })


@router.api_route("/v1/{rest:path}",
                  methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
async def v1_proxy(request: Request, rest: str) -> Response:
    st = _state(request)
    _check_token(st.cfg, request)
    if not st.cfg.v1_proxy:
        return JSONResponse(status_code=404,
                            content={"error": {"message": "the /v1 proxy is disabled",
                                               "type": "invalid_request_error"}})
    return await st.gateway.handle(request, "/v1/" + rest)
