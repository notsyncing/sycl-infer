import re
from pathlib import Path

import httpx

from sycl_infer_ui.app import create_app
from sycl_infer_ui.config import UIConfig

WEB = Path(__file__).resolve().parent.parent / "sycl_infer_ui" / "web"


def _make_web_root(tmp_path: Path) -> Path:
    """A minimal built frontend so the test does not need npm."""
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "app.js").write_text("console.log('ui');\n")
    (assets / "app.css").write_text("body { color: black; }\n")
    (assets / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>\n")
    (tmp_path / "index.html").write_text(
        "<!doctype html><html><head><title>sycl-infer UI</title>"
        "<link rel='icon' type='image/svg+xml' href='/assets/favicon.svg'>"
        "<script type='module' src='/assets/app.js'></script>"
        "<link rel='stylesheet' href='/assets/app.css'>"
        "</head><body><div id='app'></div></body></html>\n"
    )
    return tmp_path


async def test_index_assets_and_404(tmp_path: Path):
    app = create_app(UIConfig(web_root=str(_make_web_root(tmp_path))))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/")
        assert r.status_code == 200
        assert "sycl-infer" in r.text
        assert "default-src 'self'" in r.headers["content-security-policy"]

        r = await c.get("/assets/app.js")
        assert r.status_code == 200
        assert "javascript" in r.headers["content-type"]

        r = await c.get("/assets/app.css")
        assert r.status_code == 200

        r = await c.get("/favicon.ico")
        assert r.status_code == 200
        assert "svg" in r.headers["content-type"]

        r = await c.get("/assets/nope.js")
        assert r.status_code == 404

        r = await c.get("/assets/%2e%2e/%2e%2e/etc/passwd")
        assert r.status_code == 404


async def test_missing_build_is_404(tmp_path: Path):
    app = create_app(UIConfig(web_root=str(tmp_path)))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/")
        assert r.status_code == 404


def test_real_build_references_existing_assets():
    index = WEB / "index.html"
    if not index.is_file():
        import pytest

        pytest.skip("frontend not built (npm run build in src/ui/frontend)")
    html = index.read_text()
    assert "<div id=\"app\"></div>" in html
    refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', html)
    assert refs, "index.html should reference built assets"
    for ref in refs:
        assert (WEB / ref.lstrip("/")).is_file(), f"missing built asset {ref}"
