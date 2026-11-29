from mcp_collection.http import AdaptiveLimiter


def test_burst_of_429s_backs_off_once():
    # Several in-flight requests hitting the same window must not compound the
    # backoff (0.75**n): that is what once stalled a run at 0.2 req/s.
    lim = AdaptiveLimiter(rate=1.5, max_rate=1.6)
    for _ in range(4):
        lim.throttle(None)
    assert lim.rate == 1.5 * 0.75
    assert lim.throttled == 4


def test_recovers_gradually_up_to_cap():
    lim = AdaptiveLimiter(rate=1.0, max_rate=1.2, increase_every=10, step=0.1)
    for _ in range(100):
        lim.success()
    assert lim.rate == 1.2


def test_rate_floor():
    lim = AdaptiveLimiter(rate=0.6, max_rate=1.6, default_pause=0)
    for _ in range(10):
        lim.throttle(0)  # zero pause: each 429 is a new window
    assert lim.rate == lim.min_rate


def test_cancelled_waiters_do_not_leak_slots():
    # Regression: the old acquire() reserved a future slot before sleeping, so every
    # waiter cancelled by a timeout left its slot behind and later requests drifted
    # past the timeout forever (run 16, 2026-10-05: 1,663 probes never sent a byte).
    import asyncio
    import time

    async def scenario() -> float:
        lim = AdaptiveLimiter(rate=10.0, max_rate=10.0)
        await lim.acquire()  # first slot claimed immediately
        waiters = [asyncio.create_task(lim.acquire()) for _ in range(50)]
        await asyncio.sleep(0.01)
        for w in waiters:
            w.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)
        t0 = time.monotonic()
        await lim.acquire()
        return time.monotonic() - t0

    # With leaked slots this would wait ~5 s (50 x 0.1 s); fixed it waits <= one interval.
    assert asyncio.run(scenario()) < 0.3


def test_concurrent_acquires_respect_rate():
    import asyncio
    import time

    async def scenario() -> float:
        lim = AdaptiveLimiter(rate=20.0, max_rate=20.0)
        t0 = time.monotonic()
        await asyncio.gather(*(lim.acquire() for _ in range(11)))
        return time.monotonic() - t0

    elapsed = asyncio.run(scenario())
    assert 0.45 <= elapsed < 1.0  # 10 intervals of 50 ms after the first


def test_isolated_429_from_one_server_does_not_pause_globally():
    import time

    logs = []
    lim = AdaptiveLimiter(rate=4, max_rate=6, on_throttle=logs.append)
    lim.throttle(16964.0, source="one/server")  # real value seen 2026-10-05
    lim.throttle(86400.0, source="other/server")
    lim.throttle(60.0, source="third/server")
    assert lim._paused_until <= time.monotonic()  # sources alone never pause globally
    assert lim.isolated == 3 and lim.pauses == []
    assert lim.rate == 4 * 0.75  # nudged down once per window, not per 429
    assert "per-server backoff only" in logs[0]


def test_explicit_pause_is_capped_and_logged_once_per_window():
    import time

    logs = []
    lim = AdaptiveLimiter(rate=4, max_rate=6, max_pause=600, on_throttle=logs.append)
    lim.pause(86400.0, "canary refused too")
    lim.pause(86400.0, "canary refused too")  # same window
    assert lim.pauses == [600.0]
    assert 590 < lim._paused_until - time.monotonic() <= 600
    assert len(logs) == 1 and "GLOBAL pause 600s" in logs[0]


def test_registry_429_without_source_always_pauses():
    lim = AdaptiveLimiter(rate=1.5, max_rate=1.6)
    lim.throttle(None)
    assert lim.pauses == [lim.default_pause]
