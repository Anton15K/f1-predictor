"""f1-dash SSE client.

Connects to f1-dash's `GET /api/realtime` (default `http://localhost:4000`).
Emits `{"event": ..., "data": ...}` dicts matching the replay source.
Auto-reconnects with exponential backoff on disconnect (capped at 30s).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx
from httpx_sse import EventSource

log = logging.getLogger(__name__)


class F1DashSSEClient:
    def __init__(
        self,
        base_url: str = "http://localhost:4000",
        path: str = "/api/realtime",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._path = path
        self._client = httpx.AsyncClient(timeout=None, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream(self) -> AsyncIterator[dict]:
        url = f"{self._base_url}{self._path}"
        backoff = 1.0
        while True:
            try:
                async with self._client.stream("GET", url) as response:
                    response.raise_for_status()
                    event_source = EventSource(response)
                    backoff = 1.0
                    async for sse in event_source.aiter_sse():
                        try:
                            payload = json.loads(sse.data) if sse.data else {}
                        except json.JSONDecodeError:
                            log.warning("bad json in sse event; skipping")
                            continue
                        yield {"event": sse.event or "message", "data": payload}
            except (httpx.HTTPError, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                log.warning("f1-dash connection error: %s; retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
            except Exception as e:
                log.error("unexpected error in sse client: %s; retrying in %.1fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                
    async def __aenter__(self) -> F1DashSSEClient:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.aclose()
