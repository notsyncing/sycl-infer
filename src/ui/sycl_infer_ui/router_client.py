"""HTTP client for the router's OpenAI-compatible surface.

The UI never talks to a worker's HTTP port directly: the router owns routing,
model-id rewriting and the worker's error shapes.  This client is only for the
read-only views (health, status, models) and for the gateway's upstream call.
"""

from __future__ import annotations

import time
from typing import Any

import httpx


class RouterClient:
    def __init__(self, base_url: str, token: str = "", timeout_s: float = 10.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            transport=transport,
        )

    async def get_json(self, path: str, timeout_s: float | None = None) -> tuple[int, Any, str]:
        try:
            r = await self._client.get(path, timeout=timeout_s if timeout_s is not None else httpx.USE_CLIENT_DEFAULT)
        except httpx.HTTPError as exc:
            return 0, None, str(exc)
        try:
            body = r.json()
        except ValueError:
            body = None
        err = "" if r.status_code < 400 else f"HTTP {r.status_code}"
        return r.status_code, body, err

    async def health(self) -> tuple[int, Any, str]:
        return await self.get_json("/health", timeout_s=5.0)

    async def status(self) -> tuple[int, Any, str]:
        return await self.get_json("/router/status", timeout_s=10.0)

    async def models(self) -> tuple[int, Any, str]:
        return await self.get_json("/v1/models", timeout_s=10.0)

    @property
    def http(self) -> httpx.AsyncClient:
        return self._client

    async def close(self) -> None:
        await self._client.aclose()


class LastGood:
    """A value plus the monotonic time it was last successfully refreshed."""

    def __init__(self) -> None:
        self.value: Any = None
        self.at: float = 0.0
        self.error: str = ""

    def set(self, value: Any) -> None:
        self.value = value
        self.at = time.monotonic()
        self.error = ""

    def fail(self, err: str) -> None:
        self.error = err

    def age(self) -> float:
        return 0.0 if self.at == 0.0 else time.monotonic() - self.at

    def fresh(self, max_age: float) -> bool:
        return self.at > 0.0 and self.age() <= max_age
