"""FastAPI application factory, static files and the lifespan wiring."""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from . import __version__, api
from .config import UIConfig
from .control import WorkerPoller
from .gateway import Gateway
from .hooks import HookManager
from .metrics import Metrics
from .router_client import RouterClient
from .snapshot import Snapshot
from .tools.mcp_tools import MCPManager
from .tools.registry import ToolRegistry

# 'unsafe-inline' is for style attributes only (shiki spans, progress bars,
# scroll-area sizing): script-src stays 'self', so no inline script runs.
CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:; "
       "font-src 'self' data:; connect-src 'self'; script-src 'self'; "
       "style-src 'self' 'unsafe-inline'; object-src 'none'; "
       "base-uri 'none'; frame-ancestors 'none'")


class AppState:
    def __init__(self, cfg: UIConfig, metrics: Metrics, router: RouterClient,
                 poller: WorkerPoller, mcp: MCPManager, tools: ToolRegistry,
                 hooks: HookManager, snapshot: Snapshot, gateway: Gateway) -> None:
        self.cfg = cfg
        self.version = __version__
        self.metrics = metrics
        self.router = router
        self.poller = poller
        self.mcp = mcp
        self.tools = tools
        self.hooks = hooks
        self.snapshot = snapshot
        self.gateway = gateway
        self.tasks: list[asyncio.Task[Any]] = []
        self._ids = itertools.count(1)

    def next_request_id(self) -> str:
        return f"tool-{next(self._ids):08d}"


def _web_root(cfg: UIConfig) -> Path:
    return Path(cfg.web_root) if cfg.web_root else Path(__file__).resolve().parent / "web"


def create_app(cfg: UIConfig) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        router = RouterClient(cfg.router_url, cfg.router_token)
        metrics = Metrics()
        if cfg.metrics_file:
            metrics.load(cfg.metrics_file)
        poller = WorkerPoller(cfg.router_models, cfg.poll_ms / 1000.0)
        mcp = MCPManager(cfg.mcp_servers if cfg.mcp_enabled else [],
                         startup_timeout_s=cfg.mcp_startup_timeout_s,
                         call_timeout_s=cfg.mcp_call_timeout_s)
        tools = ToolRegistry(cfg, mcp)
        hooks = HookManager(cfg.hooks, plugin=cfg.plugin, capi=cfg.capi_for)
        snapshot = Snapshot(router, poller, metrics, tools, hooks, cfg.poll_ms / 1000.0)
        gateway = Gateway(cfg, router, metrics, hooks)
        st = AppState(cfg, metrics, router, poller, mcp, tools, hooks, snapshot, gateway)
        app.state.ui = st

        await mcp.start()
        await tools.start()
        if not (_web_root(cfg) / "index.html").is_file():
            logging.getLogger(__name__).warning(
                "frontend build is missing; run 'npm install && npm run build' in src/ui/frontend")
        if poller.has_work():
            st.tasks.append(asyncio.create_task(poller.run(), name="worker-poll"))
        st.tasks.append(asyncio.create_task(snapshot.run(), name="router-poll"))

        async def save_loop() -> None:
            while True:
                await asyncio.sleep(30)
                if cfg.metrics_file:
                    metrics.save(cfg.metrics_file)

        if cfg.metrics_file:
            st.tasks.append(asyncio.create_task(save_loop(), name="metrics-save"))

        try:
            yield
        finally:
            snapshot.stop()
            poller.stop()
            await poller.close()
            await tools.close()
            await router.close()
            await hooks.wait_pending()
            for t in st.tasks:
                t.cancel()
            await asyncio.gather(*st.tasks, return_exceptions=True)
            if cfg.metrics_file:
                metrics.save(cfg.metrics_file)

    app = FastAPI(title="sycl-infer-ui", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path == "/" or request.url.path.endswith(".html"):
            resp.headers["Content-Security-Policy"] = CSP
        return resp

    app.include_router(api.router)

    root = _web_root(cfg)

    @app.get("/")
    async def index() -> FileResponse:
        p = root / "index.html"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        # Browsers still probe /favicon.ico even with a <link rel="icon">.
        # The Vite build puts the icon under assets/, an older layout kept it
        # at the web root; accept either.
        for p in (root / "favicon.svg", root / "assets" / "favicon.svg"):
            if p.is_file():
                return FileResponse(p, media_type="image/svg+xml",
                                    headers={"Cache-Control": "max-age=3600"})
        raise HTTPException(status_code=404, detail="not found")

    @app.get("/assets/{path:path}")
    async def asset(path: str) -> FileResponse:
        base = root.resolve()
        # /assets/X maps to <web-root>/assets/X: the Vite build emits its
        # hashed chunks and the public files there.
        p = (base / "assets" / path).resolve()
        if base != p and base not in p.parents:
            raise HTTPException(status_code=404, detail="not found")
        if not p.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    return app
