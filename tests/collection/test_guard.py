"""The guards must stop a broken run and must NOT stop a healthy one.

The second half matters more: a 33% call-failure rate is normal for this population,
so a guard that fires on it would abort every healthy run.
"""

import pytest

from mcp_collection.guard import RunAborted, RunGuard


def test_healthy_run_at_the_measured_baseline_is_not_aborted():
    """67.3% of calls return gradeable data -- that must never trip a guard."""
    g = RunGuard()
    for i in range(1000):
        g.record_call(ok=(i % 3 != 0))   # ~33% failures, the measured baseline
        g.check()
    assert g.total == 1000


def test_total_collapse_aborts():
    g = RunGuard(max_consecutive_failures=50)
    with pytest.raises(RunAborted, match="consecutive failures"):
        for _ in range(60):
            g.record_call(ok=False)
            g.check()


def test_one_success_resets_the_consecutive_counter():
    """An isolated bad patch must not accumulate across the whole run."""
    g = RunGuard(max_consecutive_failures=10)
    for _ in range(3):
        for _ in range(9):
            g.record_call(ok=False)
        g.record_call(ok=True)
        g.check()
    assert g.total == 30


def test_slow_degradation_aborts_once_the_window_is_full():
    g = RunGuard(error_rate_window=50, max_error_rate=0.9)
    with pytest.raises(RunAborted, match="error rate"):
        for i in range(200):
            g.record_call(ok=(i % 20 == 0))   # 95% failures
            g.check()


def test_error_rate_is_not_judged_before_the_window_fills():
    """A handful of early failures must not abort a run that has barely started."""
    g = RunGuard(error_rate_window=200, max_error_rate=0.9)
    for _ in range(10):
        g.record_call(ok=False)
        g.check()          # must not raise: 10 samples say nothing
    assert g.error_rate == 1.0


def test_broken_argument_generator_aborts():
    g = RunGuard(arg_window=20, max_arg_reject_rate=0.5)
    for i in range(30):
        g.record_args(accepted=(i % 10 == 0))   # 90% rejected
        g.record_call(ok=True)
    with pytest.raises(RunAborted, match="argument sets"):
        g.check()


def test_normal_argument_rejection_rate_is_tolerated():
    """A heuristic fallback rejected ~2.2% of arguments; that is fine."""
    g = RunGuard(arg_window=100, max_arg_reject_rate=0.5)
    for i in range(300):
        g.record_args(accepted=(i % 45 != 0))
        g.record_call(ok=True)
        g.check()


def test_stall_aborts():
    g = RunGuard(stall_timeout_s=0.05)
    g.record_call(ok=True)
    import time
    time.sleep(0.08)
    with pytest.raises(RunAborted, match="no progress"):
        g.check()


def test_heartbeat_keeps_a_slow_but_live_step_alive():
    g = RunGuard(stall_timeout_s=0.05)
    import time
    for _ in range(4):
        time.sleep(0.02)
        g.heartbeat()
        g.check()


def test_status_line_includes_budget():
    g = RunGuard()
    g.record_call(ok=True)
    s = g.status(cost_usd=0.42, cap_usd=5.0)
    assert "calls=1" in s and "$0.4200/5.00" in s and "8%" in s
