"""Built-in trip conditions for ml-breaker."""

import collections
from dataclasses import dataclass
from statistics import mean
from typing import Optional, Protocol, runtime_checkable


@dataclass
class CallRecord:
    latency_ms: float
    error: Optional[Exception]  # None on success
    quality: Optional[float]    # None if no quality signal was emitted


@runtime_checkable
class Condition(Protocol):
    """Protocol for trip conditions. Any object with __call__ and reset() qualifies."""

    def __call__(self, record: CallRecord) -> bool: ...
    def reset(self) -> None: ...


# ---------------------------------------------------------------------------
# Condition protocol (structural — no ABC required)
# Each condition must implement:
#   __call__(self, record: CallRecord) -> bool
#   reset(self) -> None
#   __repr__(self) -> str
# ---------------------------------------------------------------------------


class _QualityBelow:
    """Trips when rolling mean over full window drops below threshold."""

    def __init__(self, threshold: float, window: int, score_fn):
        self.threshold = threshold
        self.window = window
        self.score_fn = score_fn  # read by breaker to apply before building CallRecord
        self._deque: collections.deque = collections.deque(maxlen=window)

    def __call__(self, record: CallRecord) -> bool:
        # trips when rolling mean over full window drops below threshold
        if record.quality is None:
            # quality-neutral call — do not append, do not trip
            return False
        self._deque.append(record.quality)
        return len(self._deque) == self.window and mean(self._deque) < self.threshold

    def reset(self) -> None:
        self._deque.clear()

    def __repr__(self) -> str:  # pragma: no cover
        return f"quality_below({self.threshold}, window={self.window})"


def quality_below(threshold: float, window: int = 20, score_fn=None) -> _QualityBelow:
    """Return a condition that trips when the rolling mean quality drops below threshold."""
    return _QualityBelow(threshold=threshold, window=window, score_fn=score_fn)


class _LatencyAbove:
    """Trips when every latency in a full window exceeds the threshold."""

    def __init__(self, threshold_ms: float, window: int):
        self.threshold_ms = threshold_ms
        self.window = window
        self._deque: collections.deque = collections.deque(maxlen=window)

    def __call__(self, record: CallRecord) -> bool:
        self._deque.append(record.latency_ms)
        return (
            len(self._deque) == self.window
            and all(ms > self.threshold_ms for ms in self._deque)
        )

    def reset(self) -> None:
        self._deque.clear()

    def __repr__(self) -> str:  # pragma: no cover
        return f"latency_above({self.threshold_ms}, window={self.window})"


def latency_above(threshold_ms: float, window: int = 20) -> _LatencyAbove:
    """Return a condition that trips when all latencies in the window exceed threshold_ms."""
    return _LatencyAbove(threshold_ms=threshold_ms, window=window)


class _ErrorRateAbove:
    """Trips when the rolling error rate in a full window exceeds the threshold."""

    def __init__(self, rate: float, window: int):
        self.rate = rate
        self.window = window
        self._deque: collections.deque = collections.deque(maxlen=window)

    def __call__(self, record: CallRecord) -> bool:
        self._deque.append(1.0 if record.error is not None else 0.0)
        return len(self._deque) == self.window and mean(self._deque) > self.rate

    def reset(self) -> None:
        self._deque.clear()

    def __repr__(self) -> str:  # pragma: no cover
        return f"error_rate_above({self.rate}, window={self.window})"


def error_rate_above(rate: float, window: int = 20) -> _ErrorRateAbove:
    """Return a condition that trips when the rolling error rate exceeds rate."""
    return _ErrorRateAbove(rate=rate, window=window)


class _ConsecutiveFailures:
    """Trips when there are n or more consecutive errors."""

    def __init__(self, n: int):
        self.n = n
        self._count: int = 0

    def __call__(self, record: CallRecord) -> bool:
        if record.error is not None:
            self._count += 1
        else:
            self._count = 0
        return self._count >= self.n

    def reset(self) -> None:
        self._count = 0

    def __repr__(self) -> str:  # pragma: no cover
        return f"consecutive_failures({self.n})"


def consecutive_failures(n: int) -> _ConsecutiveFailures:
    """Return a condition that trips after n consecutive errors."""
    return _ConsecutiveFailures(n=n)


class _AnyOf:
    """Short-circuit OR over multiple conditions."""

    def __init__(self, conditions):
        self._conditions = conditions

    def __call__(self, record: CallRecord) -> bool:
        for cond in self._conditions:
            if cond(record):
                return True
        return False

    def reset(self) -> None:
        for cond in self._conditions:
            cond.reset()

    def __repr__(self) -> str:  # pragma: no cover
        inner = ", ".join(repr(c) for c in self._conditions)
        return f"any_of({inner})"


def any_of(*conditions) -> _AnyOf:
    """Return a condition that trips if any child condition trips (short-circuit OR)."""
    if len(conditions) < 2:
        raise ValueError("any_of requires at least 2 conditions")
    return _AnyOf(conditions)


class _AllOf:
    """Non-short-circuit AND over multiple conditions (all windows are always updated)."""

    def __init__(self, conditions):
        self._conditions = conditions

    def __call__(self, record: CallRecord) -> bool:
        # Evaluate ALL conditions so every window stays current
        results = [cond(record) for cond in self._conditions]
        return all(results)

    def reset(self) -> None:
        for cond in self._conditions:
            cond.reset()

    def __repr__(self) -> str:  # pragma: no cover
        inner = ", ".join(repr(c) for c in self._conditions)
        return f"all_of({inner})"


def all_of(*conditions) -> _AllOf:
    """Return a condition that trips only when all child conditions trip (non-short-circuit AND)."""
    if len(conditions) < 2:
        raise ValueError("all_of requires at least 2 conditions")
    return _AllOf(conditions)
