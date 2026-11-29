"""RawMCP against httpx.MockTransport: no network."""

import asyncio
import json
import time

import httpx
import pytest

from mcp_collection import config, probe
from mcp_collection.http import AdaptiveLimiter


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setattr(probe, "api_key", lambda: "k")
    monkeypatch.setattr(config, "api_key", lambda: "k")


def ok_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"ok": True}})


def run(handler, limiter=None, **kw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mcp = probe.RawMCP(client, limiter or AdaptiveLimiter(rate=100, max_rate=100), "a/b")
            return await mcp.request("tools/list")

    return asyncio.run(go())


def test_limiter_wait_is_not_counted_against_the_request_deadline(monkeypatch):
    # The limiter holds the request for longer than the deadline; the server is fast.
    # The old design (budget including limiter waits) recorded this as a timeout.
    monkeypatch.setattr(probe, "REQUEST_DEADLINE", 0.2)
    lim = AdaptiveLimiter(rate=100, max_rate=100)
    lim._paused_until = time.monotonic() + 0.4
    out = run(ok_response, lim)
    assert out.error is None and out.message["result"] == {"ok": True}


def test_hanging_server_hits_request_deadline(monkeypatch):
    monkeypatch.setattr(probe, "REQUEST_DEADLINE", 0.2)

    async def hang(request):
        await asyncio.sleep(5)
        return ok_response(request)

    out = run(hang)
    assert out.error.startswith("RequestDeadline")


def test_retry_after_bare_429_resends_the_original_request(monkeypatch):
    # Regression: the SSE loop reused the name `msg`, so a retry posted the parsed
    # response (or None) instead of the request.
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(
                429, headers={"content-type": "text/event-stream", "retry-after": "0"}, text="data: {}\n\n"
            )
        return ok_response(request)

    out = run(handler)
    assert out.message["result"] == {"ok": True}
    assert len(seen) == 2 and seen[0] == seen[1] and seen[1]["method"] == "tools/list"


def test_upstream_jsonrpc_429_is_recorded_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "500/day for anonymous"}})

    out = run(handler)
    assert len(calls) == 1 and out.status == 429 and out.message["error"]["code"] == -32000


def _guard_run(canary_status: int):
    """Three different servers 429 within the window; the canary answers `canary_status`."""
    canary_calls = []

    def handler(request):
        if probe.CANARY in request.url.path:
            canary_calls.append(1)
            return httpx.Response(canary_status, headers={"retry-after": "120"}, text="")
        return httpx.Response(429, headers={"retry-after": "86400"}, text="Too Many Attempts.")

    async def go():
        lim = AdaptiveLimiter(rate=100, max_rate=100)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            guard = probe.GatewayGuard(client, lim, log=lambda m: None)
            for qn in ("a/1", "b/2", "c/3", "d/4"):
                await guard.on_429(qn, 86400.0)
            return lim, guard

    lim, guard = asyncio.run(go())
    return lim, guard, canary_calls


def test_upstream_429s_from_several_servers_do_not_pause_when_canary_is_fine():
    # The stage-2 misfire: a re-probe queue full of throttling servers looked "global".
    lim, guard, calls = _guard_run(200)
    assert len(calls) == 1  # checked once, not once per 429 (recheck interval)
    assert guard.checks == 1 and guard.confirmed == 0
    assert lim.pauses == []


def test_gateway_wide_429_confirmed_by_canary_pauses():
    lim, guard, calls = _guard_run(429)
    assert guard.confirmed == 1
    assert lim.pauses == [120.0]  # canary's own Retry-After, capped
