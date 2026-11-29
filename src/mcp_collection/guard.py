"""Health guards for a long collection run.

`CostLedger` (harness.py) already refuses a call that would cross the dollar cap, so
money is covered. What is not covered is a run that keeps going while producing
garbage: Phase A makes ~89k calls over several hours, and the failure modes that
actually showed up during this project were all silent.

Observed, and the guard each one motivates:

  * a server exhausted the MCP client's retries and then sat there -- 7+ minutes of
    total silence with the process alive          -> stall_timeout_s
  * an API key expiring or the gateway going down turns every call into an error,
    and the run would happily burn the remaining hours                -> max_consecutive_failures
  * slower degradation (rate limiting, network) that never trips the consecutive
    counter but makes the data worthless                              -> error_rate_window
  * an argument generator drifting into invalid JSON, so every call is rejected by
    the server for a reason that is ours, not theirs                  -> arg_reject_rate

Thresholds are deliberately loose. A ~33% call-failure rate is NORMAL for this
population (measured: 67.3% of calls return gradeable data), so a guard that fires
below that would abort healthy runs.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


class RunAborted(RuntimeError):
    """Raised when a guard decides the run is no longer producing useful data."""


@dataclass
class RunGuard:
    # A call that neither succeeds nor fails for this long means something is wedged.
    stall_timeout_s: float = 300.0
    # Total collapse: the gateway, the key, or the network is gone.
    max_consecutive_failures: int = 50
    # Slow degradation. 0.90 sits far above the ~33% baseline failure rate.
    error_rate_window: int = 200
    max_error_rate: float = 0.90
    # Our own generator producing unusable arguments.
    arg_window: int = 100
    max_arg_reject_rate: float = 0.50

    _results: deque[bool] = field(default_factory=lambda: deque(maxlen=200), init=False)
    _arg_results: deque[bool] = field(default_factory=lambda: deque(maxlen=100), init=False)
    _consecutive_failures: int = field(default=0, init=False)
    _last_progress: float = field(default_factory=time.monotonic, init=False)
    total: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._results = deque(maxlen=self.error_rate_window)
        self._arg_results = deque(maxlen=self.arg_window)

    # ---------------------------------------------------------------- recording
    def record_call(self, ok: bool) -> None:
        """One completed MCP call. `ok` means we got a usable response back."""
        self.total += 1
        self._results.append(ok)
        self._last_progress = time.monotonic()
        if ok:
            self._consecutive_failures = 0
        else:
            self.failures += 1
            self._consecutive_failures += 1

    def record_args(self, accepted: bool) -> None:
        """One generated argument set: did the server accept its shape?"""
        self._arg_results.append(accepted)

    def heartbeat(self) -> None:
        """Call from a long-running step that has not finished a call yet."""
        self._last_progress = time.monotonic()

    # ---------------------------------------------------------------- checking
    @property
    def error_rate(self) -> float:
        return 0.0 if not self._results else 1 - sum(self._results) / len(self._results)

    @property
    def arg_reject_rate(self) -> float:
        return 0.0 if not self._arg_results else 1 - sum(self._arg_results) / len(self._arg_results)

    @property
    def seconds_since_progress(self) -> float:
        return time.monotonic() - self._last_progress

    def check(self) -> None:
        """Raise RunAborted if the run has stopped being worth continuing."""
        if self._consecutive_failures >= self.max_consecutive_failures:
            raise RunAborted(
                f"{self._consecutive_failures} consecutive failures -- gateway, API key or "
                f"network is likely down. Stopped after {self.total} calls.")

        if len(self._results) == self._results.maxlen and self.error_rate > self.max_error_rate:
            raise RunAborted(
                f"error rate {self.error_rate:.0%} over the last {len(self._results)} calls "
                f"exceeds {self.max_error_rate:.0%}. Stopped after {self.total} calls.")

        if len(self._arg_results) == self._arg_results.maxlen and self.arg_reject_rate > self.max_arg_reject_rate:
            raise RunAborted(
                f"{self.arg_reject_rate:.0%} of the last {len(self._arg_results)} generated "
                f"argument sets were rejected -- the generator is producing unusable input.")

        if self.seconds_since_progress > self.stall_timeout_s:
            raise RunAborted(
                f"no progress for {self.seconds_since_progress:.0f}s (limit {self.stall_timeout_s:.0f}s) "
                f"-- something is wedged. Stopped after {self.total} calls.")

    # ---------------------------------------------------------------- reporting
    def status(self, cost_usd: float | None = None, cap_usd: float | None = None) -> str:
        parts = [f"calls={self.total}", f"fail={self.failures}",
                 f"err_rate={self.error_rate:.0%}"]
        if self._arg_results:
            parts.append(f"arg_reject={self.arg_reject_rate:.0%}")
        if cost_usd is not None:
            budget = f"${cost_usd:.4f}"
            if cap_usd:
                budget += f"/{cap_usd:.2f} ({100 * cost_usd / cap_usd:.0f}%)"
            parts.append(budget)
        return "  ".join(parts)
