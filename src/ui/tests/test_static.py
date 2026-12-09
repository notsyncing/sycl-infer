import httpx

from sycl_infer_ui.app import create_app
from sycl_infer_ui.config import UIConfig


async def test_index_assets_and_404():
    app = create_app(UIConfig())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/")
        assert r.status_code == 200
        assert "sycl-infer" in r.text
        assert "default-src 'self'" in r.headers["content-security-policy"]

        r = await c.get("/assets/app.js")
        assert r.status_code == 200
        assert "javascript" in r.headers["content-type"]

        r = await c.get("/assets/styles/app.css")
        assert r.status_code == 200

        r = await c.get("/assets/nope.js")
        assert r.status_code == 404

        r = await c.get("/assets/%2e%2e/%2e%2e/etc/passwd")
        assert r.status_code == 404
