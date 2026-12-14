import httpx

from sycl_infer_ui.app import create_app
from sycl_infer_ui.config import HookConfig, UIConfig

HOOK = """
from sycl_infer_ui.plugin import hook, main

@hook("before_request")
def add(req, ctx):
    req.inject_system("API")

if __name__ == "__main__":
    main()
"""


def _app(tmp_path, **kw):
    path = tmp_path / "hook.py"
    path.write_text(kw.pop("script", HOOK), encoding="utf-8")
    cfg = UIConfig(router_url="http://127.0.0.1:9", poll_ms=60000, web_root=str(tmp_path),
                   hooks=[HookConfig(name="h", path=str(path), mode="in_process", **kw)])
    return create_app(cfg), path


async def test_hooks_api_lists_and_refreshes(tmp_path):
    app, path = _app(tmp_path)
    # The routes read app.state.ui, which the lifespan sets up.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            r = await c.get("/ui/api/hooks")
            assert r.status_code == 200
            (row,) = r.json()
            assert row["name"] == "h" and row["mode"] == "in_process"
            assert row["file"]["exists"] is True
            assert row["declared"] == {"hooks": [], "tools": []}

            r = await c.post("/ui/api/hooks/refresh", json={"name": "h"})
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["results"][0]["declared"]["hooks"] == ["before_request"]

            r = await c.get("/ui/api/hooks")
            assert r.json()[0]["declared"]["hooks"] == ["before_request"]

            # A broken edit is reported, not raised, and the list keeps it.
            path.write_text("def broken(:\n", encoding="utf-8")
            r = await c.post("/ui/api/hooks/refresh", json={"name": "h"})
            assert r.status_code == 200
            assert r.json()["ok"] is False
            assert r.json()["results"][0]["error"]

            r = await c.post("/ui/api/hooks/refresh", json={})
            assert r.status_code == 200 and r.json()["ok"] is False

            r = await c.post("/ui/api/hooks/refresh", json={"name": "nope"})
            assert r.status_code == 404


async def test_inflight_and_recent_api_are_wired(tmp_path):
    app, _ = _app(tmp_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            r = await c.get("/ui/api/inflight")
            assert r.status_code == 200
            assert r.json() == []
            r = await c.get("/ui/api/requests?limit=5")
            assert r.status_code == 200
            assert r.json() == []
