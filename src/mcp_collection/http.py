"""Polite async HTTP: an adaptive rate limiter and a retrying GET.

Smithery sends no rate-limit headers and no Retry-After. Measured (2026-10-05) on
api.smithery.ai: about 100 requests, then `{"error":"Rate limit exceeded"}`, whether
sent at 3 or 4 req/s and with or without an API key; a steady 1.6 req/s for 250
requests never hit it. So roughly 100 requests/minute per IP. The limiter runs just
under that, and on a 429 pauses and backs off multiplicatively (AIMD, the idea TCP
uses for congestion control) without collapsing to a crawl.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from .config import USER_AGENT

REGISTRY_RATE = 1.5  # req/s, just under the measured ~100/min
REGISTRY_MAX_RATE = 1.6


@dataclass
class AdaptiveLimiter:
    rate: float  # current requests per second
    max_rate: float
    min_rate: float = 0.5
    increase_every: int = 100  # successes before rate += step
    step: float = 0.1
    backoff: float = 0.75  # rate multiplier on 429
    default_pause: float = 20.0  # seconds to pause on 429 without Retry-After
    max_pause: float = 600.0  # cap on a server-requested Retry-After
    window: float = 30.0  # isolated 429s nudge the rate down at most once per window
    on_throttle: Callable[[str], None] | None = None  # log hook, so pauses are visible
    _next_slot: float = 0.0
    _successes: int = 0
    _paused_until: float = 0.0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    throttled: int = 0  # 429s seen, for reporting
    pauses: list[float] = field(default_factory=list)  # seconds paused globally
    isolated: int = 0  # 429s attributed to a single source, no global pause
    _cooldown_until: float = 0.0

    async def acquire(self) -> None:
        # Claim a slot only when it is actually due. Reserving a future slot and then
        # sleeping leaks that slot if the caller is cancelled while asleep (e.g. by a
        # per-server timeout); enough leaked slots pushed every request past the
        # timeout and stalled a whole probe run. Waiting here claims nothing.
        while True:
            async with self._lock:
                now = time.monotonic()
                ready = max(self._next_slot, self._paused_until)
                if now >= ready:
                    self._next_slot = now + 1.0 / self.rate
                    return
                wait = ready - now
            await asyncio.sleep(wait)

    def success(self) -> None:
        self._successes += 1
        if self._successes >= self.increase_every:
            self._successes = 0
            self.rate = min(self.max_rate, self.rate + self.step)

    def throttle(self, retry_after: float | None, source: str | None = None) -> None:
        """Record a 429.

        Without `source` (registry API): the API itself throttled us, pause globally.
        With `source` (one MCP server via the gateway): a plain 429 there is usually the
        upstream server's own limit (seen: Retry-After 16964 and 86400 from single
        servers). Only nudge the rate down; a global pause needs evidence, see
        `pause()` and probe.GatewayGuard.
        """
        self.throttled += 1
        self._successes = 0
        if source is not None:
            self.isolated += 1
            now = time.monotonic()
            if now >= self._cooldown_until:
                self.rate = max(self.min_rate, self.rate * self.backoff)
                self._cooldown_until = now + self.window
            if self.on_throttle:
                self.on_throttle(f"429 from {source} (Retry-After={retry_after}); per-server backoff only")
            return
        self.pause(retry_after, "registry 429")

    def pause(self, retry_after: float | None, reason: str) -> None:
        """Pause all requests (capped), and back the rate off once per pause window."""
        if time.monotonic() < self._paused_until:
            return  # already pausing; other in-flight requests hit the same window
        self.rate = max(self.min_rate, self.rate * self.backoff)
        pause = min(retry_after if retry_after is not None else self.default_pause, self.max_pause)
        self._paused_until = time.monotonic() + pause
        self.pauses.append(pause)
        if self.on_throttle:
            self.on_throttle(
                f"GLOBAL pause {pause:.0f}s ({reason}; Retry-After={retry_after}), rate now {self.rate:.2f} req/s"
            )


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # HTTP-date form; fall back to the default pause


def make_client(timeout: float = 30.0, headers: dict[str, str] | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=timeout,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})},
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
    )


class FetchError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


async def get_json(
    client: httpx.AsyncClient,
    url: str,
    limiter: AdaptiveLimiter,
    params: dict | None = None,
    retries: int = 6,
    ok_statuses: tuple[int, ...] = (200,),
) -> tuple[int, dict | None, str]:
    """GET with rate limiting and retries.

    Returns (status, parsed_json_or_None, raw_text). Statuses in `ok_statuses` and
    any 4xx other than 429 are returned to the caller (a 404 is data, not an
    error). 429, 5xx and transport errors are retried with backoff.
    """
    last: str = ""
    for attempt in range(retries):
        await limiter.acquire()
        try:
            r = await client.get(url, params=params)
        except httpx.TransportError as e:
            last = f"{type(e).__name__}: {e}"
            await asyncio.sleep(min(60, 2**attempt + random.random()))
            continue
        if r.status_code == 429:
            limiter.throttle(parse_retry_after(r.headers.get("retry-after")))
            last = "429"
            continue
        if r.status_code >= 500:
            last = f"{r.status_code}: {r.text[:200]}"
            await asyncio.sleep(min(60, 2**attempt + random.random()))
            continue
        limiter.success()
        if r.status_code in ok_statuses:
            return r.status_code, r.json(), r.text
        return r.status_code, None, r.text
    raise FetchError(f"giving up on {url} after {retries} attempts: {last}")
