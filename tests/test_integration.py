"""Integration tests for ml-breaker — full lifecycle and feature composition."""

import time
from unittest.mock import patch

import pytest

from ml_breaker import CircuitBreakerOpen, State, circuit_breaker
from ml_breaker._conditions import (
    any_of,
    consecutive_failures,
    latency_above,
    quality_below,
)
from ml_breaker._context import report_quality


# ---------------------------------------------------------------------------
# 1. Full lifecycle: CLOSED → OPEN → HALF_OPEN → CLOSED
# ---------------------------------------------------------------------------

def test_full_lifecycle_closed_open_halfopen_closed():
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        should_fail = [True]

        @circuit_breaker(
            trip_on=consecutive_failures(2),
            fallback=None,  # use None so the final trip call doesn't raise CircuitBreakerOpen
            half_open_after=60.0,
            recovery_threshold=2,
            name="test_lifecycle",
        )
        def fn():
            if should_fail[0]:
                raise RuntimeError("fail")
            return "ok"

        breaker = fn.breaker
        assert breaker.state == State.CLOSED

        # First failure: count=1, no trip
        try:
            fn()
        except RuntimeError:
            pass

        assert breaker.state == State.CLOSED

        # Second failure: count=2, trips → fallback=None returned
        result = fn()
        assert result is None
        assert breaker.state == State.OPEN

        # Simulate time passing
        call_times[0] = 100.0
        should_fail[0] = False

        # First probe → transitions OPEN → HALF_OPEN, then probe succeeds
        fn()
        assert breaker.state == State.HALF_OPEN

        # Second probe → HALF_OPEN → CLOSED
        fn()
        assert breaker.state == State.CLOSED


# ---------------------------------------------------------------------------
# 2. report_quality side channel: quality_below trips correctly on mean
# ---------------------------------------------------------------------------

def test_report_quality_side_channel():
    @circuit_breaker(
        trip_on=quality_below(threshold=0.5, window=3),
        fallback="raise",
        name="test_report_quality",
    )
    def fn(score):
        report_quality(score)
        return "result"

    # Fill window with quality below threshold
    fn(0.2)
    fn(0.2)
    # Third call: window full, mean=0.2 < 0.5 → trips immediately
    # fallback="raise" means CircuitBreakerOpen is raised on the tripping call itself
    with pytest.raises(CircuitBreakerOpen):
        fn(0.2)


# ---------------------------------------------------------------------------
# 3. score_fn shortcut: quality_below with score_fn; no report_quality needed
# ---------------------------------------------------------------------------

def test_score_fn_shortcut():
    @circuit_breaker(
        trip_on=quality_below(threshold=0.5, window=3, score_fn=lambda r: r),
        fallback="raise",
        name="test_score_fn",
    )
    def fn(score):
        return score  # result is the score itself

    fn(0.2)
    fn(0.2)
    # 3rd call: window full, mean=0.2 < 0.5 → trips immediately → fallback="raise" raises
    with pytest.raises(CircuitBreakerOpen):
        fn(0.2)


# ---------------------------------------------------------------------------
# 4. require_quality_signal=True, fn never calls report_quality → trips on -inf
# ---------------------------------------------------------------------------

def test_require_quality_signal_true_missing():
    @circuit_breaker(
        trip_on=quality_below(threshold=0.0, window=3),
        fallback="raise",
        require_quality_signal=True,
        name="test_require_quality_true",
    )
    def fn():
        # Never calls report_quality
        return "ok"

    # Missing quality signal → treated as -inf which is < 0.0 threshold
    fn()
    fn()
    # 3rd call: window full, all -inf → mean=-inf < 0.0 → trips immediately
    # fallback="raise" raises CircuitBreakerOpen on the tripping call
    with pytest.raises(CircuitBreakerOpen):
        fn()


# ---------------------------------------------------------------------------
# 5. require_quality_signal=False (default), fn never calls report_quality → never trips
# ---------------------------------------------------------------------------

def test_require_quality_signal_false_permissive():
    @circuit_breaker(
        trip_on=quality_below(threshold=0.5, window=3),
        fallback="raise",
        require_quality_signal=False,
        name="test_require_quality_false",
    )
    def fn():
        # Never calls report_quality
        return "ok"

    # quality=None → neutral, not appended to window → never trips
    for _ in range(20):
        result = fn()
        assert result == "ok"

    assert fn.breaker.state == State.CLOSED


# ---------------------------------------------------------------------------
# 6. Shared name= shares breaker state between two functions
# ---------------------------------------------------------------------------

def test_shared_name_shares_breaker_state():
    # The FIRST registration owns the breaker config.
    # The second decorator reuses the existing breaker from the registry.
    @circuit_breaker(
        trip_on=consecutive_failures(1),
        fallback="shared_fallback",
        name="shared_integration",
    )
    def fn1():
        raise RuntimeError("fn1 fails")

    @circuit_breaker(
        trip_on=consecutive_failures(1),
        fallback="shared_fallback",
        name="shared_integration",
    )
    def fn2():
        return "fn2 ok"

    assert fn1.breaker is fn2.breaker

    # Trip via fn1 (the tripping call resolves the fallback = "shared_fallback")
    result = fn1()
    assert result == "shared_fallback"

    assert fn1.breaker.state == State.OPEN

    # fn2 uses the same open breaker → returns shared fallback
    result2 = fn2()
    assert result2 == "shared_fallback"


# ---------------------------------------------------------------------------
# 7. any_of composition: triggers on quality condition
# ---------------------------------------------------------------------------

def test_any_of_composition_trips_on_either():
    @circuit_breaker(
        trip_on=any_of(
            quality_below(threshold=0.5, window=3),
            latency_above(threshold_ms=10000.0, window=3),
        ),
        fallback="raise",
        name="test_any_of_integration",
    )
    def fn(score):
        report_quality(score)
        return "result"

    # Fill window with quality below threshold → quality_below fires on 3rd call
    fn(0.2)
    fn(0.2)
    # 3rd call: window full → trips immediately → fallback="raise" raises CircuitBreakerOpen
    with pytest.raises(CircuitBreakerOpen):
        fn(0.2)


# ---------------------------------------------------------------------------
# 8. report_quality rejects non-numeric types (covers _context.py L14)
# ---------------------------------------------------------------------------

def test_report_quality_rejects_invalid_types():
    with pytest.raises(TypeError):
        report_quality(True)       # bool rejected despite bool subclassing int
    with pytest.raises(TypeError):
        report_quality("0.5")      # string rejected
    with pytest.raises(TypeError):
        report_quality(None)       # None rejected


# ---------------------------------------------------------------------------
# 9. score_fn that raises → quality=None (neutral), never trips (covers L107-108)
# ---------------------------------------------------------------------------

def test_score_fn_exception_treated_as_no_quality():
    @circuit_breaker(
        trip_on=quality_below(threshold=0.5, window=3, score_fn=lambda r: 1 / 0),
        fallback="raise",
        require_quality_signal=False,
        name="test_score_fn_exception",
    )
    def fn():
        return "ok"

    # score_fn always raises ZeroDivisionError → quality=None → neutral → never trips
    for _ in range(10):
        result = fn()
        assert result == "ok"

    assert fn.breaker.state == State.CLOSED


# ---------------------------------------------------------------------------
# 10. __version__ is exported and matches pyproject.toml
# ---------------------------------------------------------------------------

def test_version_exported():
    import ml_breaker
    assert hasattr(ml_breaker, "__version__")
    assert ml_breaker.__version__ == "0.1.1"


# ---------------------------------------------------------------------------
# 11. Condition Protocol: built-in conditions satisfy it; plain callables do not
# ---------------------------------------------------------------------------

def test_condition_protocol():
    from ml_breaker import Condition
    from ml_breaker._conditions import (
        quality_below, latency_above, error_rate_above,
        consecutive_failures, any_of, all_of,
    )
    for cond in [
        quality_below(0.7),
        latency_above(1000),
        error_rate_above(0.5),
        consecutive_failures(3),
        any_of(consecutive_failures(2), consecutive_failures(3)),
        all_of(consecutive_failures(2), consecutive_failures(3)),
    ]:
        assert isinstance(cond, Condition), f"{cond!r} should satisfy Condition protocol"

    # A plain callable without reset() does NOT satisfy the protocol
    assert not isinstance(lambda r: True, Condition)
