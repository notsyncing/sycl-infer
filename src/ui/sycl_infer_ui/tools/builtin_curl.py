"""Built-in ``curl``: a structured HTTP fetch, not a shell.

It is deliberately named after the tool people know, but it takes JSON
arguments and never invokes a shell.  The SSRF policy mirrors the C++ server's
``url_fetch.cpp``: resolve the host, reject every non-public address unless
explicitly allowed, and re-check on every redirect.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

MAX_BYTES_CAP = 4 * 1024 * 1024
MAX_REDIRECTS = 5

SPEC = {
    "name": "curl",
    "description": "Fetch a web page or HTTP API and return its status, headers and body.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http(s) URL"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"],
                       "default": "GET"},
            "headers": {"type": "object", "additionalProperties": {"type": "string"}},
            "body": {"type": "string"},
            "format": {"type": "string", "enum": ["text", "html", "json"], "default": "text"},
            "max_bytes": {"type": "integer", "default": 1048576},
            "timeout_s": {"type": "number", "default": 20},
            "follow_redirects": {"type": "boolean", "default": True},
        },
        "required": ["url"],
    },
}


class ToolError(RuntimeError):
    pass


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "pre"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
    except Exception:  # noqa: BLE001 - malformed HTML returns the raw text
        return html
    text = "".join(p.parts)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


async def _check_host(host: str, port: int, allow_private: bool) -> None:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError(f"cannot resolve {host}: {exc}") from exc
    if not infos:
        raise ToolError(f"cannot resolve {host}")
    for info in infos:
        raw = info[4][0]
        try:
            ip = ipaddress.ip_address(raw.split("%", 1)[0])
        except ValueError:
            raise ToolError(f"unexpected address {raw!r} for {host}") from None
        if not allow_private and not ip.is_global:
            raise ToolError(f"{host} resolves to a non-public address ({ip}); "
                            "set allow_private for a local service")


def _decode(data: bytes, content_type: str) -> str:
    charset = "utf-8"
    for part in content_type.split(";")[1:]:
        k, _, v = part.strip().partition("=")
        if k.lower() == "charset" and v:
            charset = v.strip('"')
    try:
        return data.decode(charset, "replace")
    except LookupError:
        return data.decode("utf-8", "replace")


async def run(args: dict[str, Any], *, allow_private: bool = False,
              max_bytes_cap: int = MAX_BYTES_CAP) -> dict[str, Any]:
    url = str(args.get("url", ""))
    if not url:
        raise ToolError("url is required")
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ToolError("only http(s) URLs are allowed")
    method = str(args.get("method", "GET")).upper()
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"):
        raise ToolError(f"unsupported method {method}")
    headers = {str(k): str(v) for k, v in (args.get("headers") or {}).items()}
    headers.pop("Host", None)
    headers.pop("host", None)
    body = args.get("body")
    fmt = str(args.get("format", "text"))
    if fmt not in ("text", "html", "json"):
        raise ToolError("format must be text|html|json")
    max_bytes = min(max(int(args.get("max_bytes", 1_048_576)), 1), max_bytes_cap)
    timeout_s = min(max(float(args.get("timeout_s", 20)), 0.1), 60.0)
    follow = bool(args.get("follow_redirects", True))
    port = u.port or (443 if u.scheme == "https" else 80)

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0),
                                 follow_redirects=False) as client:
        for hop in range(MAX_REDIRECTS + 1):
            await _check_host(u.hostname, port, allow_private)
            async with client.stream(method, url, headers=headers,
                                     content=body.encode() if isinstance(body, str) else None) as resp:
                if follow and resp.status_code in (301, 302, 303, 307, 308) and hop < MAX_REDIRECTS:
                    loc = resp.headers.get("location")
                    if not loc:
                        break
                    url = urljoin(str(resp.url), loc)
                    u = urlparse(url)
                    if u.scheme not in ("http", "https") or not u.hostname:
                        raise ToolError("redirected to a non-http(s) URL")
                    port = u.port or (443 if u.scheme == "https" else 80)
                    if resp.status_code == 303:
                        method, body = "GET", None
                    continue
                buf = bytearray()
                truncated = False
                async for chunk in resp.aiter_bytes():
                    room = max_bytes - len(buf)
                    if room <= 0:
                        truncated = True
                        break
                    if len(chunk) > room:
                        buf.extend(chunk[:room])
                        truncated = True
                        break
                    buf.extend(chunk)
                ct = resp.headers.get("content-type", "")
                text = _decode(bytes(buf), ct)
                if fmt == "text" and "html" in ct.lower():
                    text = html_to_text(text)
                elif fmt == "json" or "json" in ct.lower():
                    try:
                        text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                    except ValueError:
                        pass
                out = {
                    "status": resp.status_code,
                    "content_type": ct,
                    "final_url": str(resp.url),
                    "truncated": truncated,
                    "body": text,
                }
                return {"content": json.dumps(out, ensure_ascii=False)}
    return {"content": json.dumps({"error": "too many redirects"})}
