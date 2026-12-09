import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sycl_infer_ui.config import BashConfig
from sycl_infer_ui.tools import builtin_bash, builtin_curl


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/page")
            self.end_headers()
            return
        body = b"<html><body><h1>Hello</h1><script>bad()</script><p>World</p></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def http_url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()


async def test_curl_fetches_and_strips_html(http_url):
    res = await builtin_curl.run({"url": http_url + "/page"}, allow_private=True)
    assert "Hello" in res["content"]
    assert "World" in res["content"]
    assert "<h1>" not in res["content"]
    assert "bad()" not in res["content"]


async def test_curl_follows_redirect(http_url):
    res = await builtin_curl.run({"url": http_url + "/redirect", "format": "html"}, allow_private=True)
    assert '"status": 200' in res["content"]
    assert "/page" in res["content"]


async def test_curl_truncates(http_url):
    res = await builtin_curl.run({"url": http_url + "/page", "max_bytes": 16}, allow_private=True)
    assert '"truncated": true' in res["content"]


async def test_curl_rejects_private_address_by_default(http_url):
    with pytest.raises(builtin_curl.ToolError, match="non-public"):
        await builtin_curl.run({"url": http_url + "/page"}, allow_private=False)


async def test_curl_rejects_non_http():
    with pytest.raises(builtin_curl.ToolError):
        await builtin_curl.run({"url": "file:///etc/passwd"}, allow_private=True)


async def test_bash_runs_in_workspace(tmp_path):
    cfg = BashConfig(enabled=True, workdir=str(tmp_path))
    res = await builtin_bash.run({"command": "echo hi; pwd"}, cfg)
    assert res["is_error"] is False
    assert "hi" in res["content"]
    assert str(tmp_path) in res["content"]


async def test_bash_timeout(tmp_path):
    cfg = BashConfig(enabled=True, workdir=str(tmp_path))
    res = await builtin_bash.run({"command": "sleep 5", "timeout_s": 0.3}, cfg)
    assert res["is_error"] is True
    assert "(timeout)" in res["content"]


async def test_bash_does_not_inherit_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("SYCL_INFER_ROUTER_TOKEN", "top-secret")
    monkeypatch.setenv("MY_MCP_TOKEN", "mcp-secret")
    cfg = BashConfig(enabled=True, workdir=str(tmp_path))
    res = await builtin_bash.run({"command": "env"}, cfg)
    assert "top-secret" not in res["content"]
    assert "mcp-secret" not in res["content"]


async def test_bash_cwd_cannot_escape(tmp_path):
    cfg = BashConfig(enabled=True, workdir=str(tmp_path / "ws"))
    (tmp_path / "ws").mkdir()
    with pytest.raises(builtin_bash.ToolError, match="escapes"):
        await builtin_bash.run({"command": "pwd", "cwd": ".."}, cfg)


async def test_bash_deny_pattern(tmp_path):
    cfg = BashConfig(enabled=True, workdir=str(tmp_path), deny_patterns=[r"rm\s+-rf"])
    with pytest.raises(builtin_bash.ToolError, match="deny pattern"):
        await builtin_bash.run({"command": "rm -rf /tmp/nope"}, cfg)
