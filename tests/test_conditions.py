"""Tests for ml_breaker._conditions — trip condition implementations."""

from unittest.mock import MagicMock

import pytest

from ml_breaker._conditions import (
    CallRecord,
    all_of,
    any_of,
    consecutive_failures,
    error_rate_above,
    latency_above,
    quality_below,
)


def _ok(quality=None, latency_ms=0.0):
    """Helper: successful record with given quality and latency."""
    return CallRecord(latency_ms=latency_ms, error=None, quality=quality)


def _err(quality=None, latency_ms=0.0):
    """Helper: error record."""
    return CallRecord(latency_ms=latency_ms, error=RuntimeError("fail"), quality=quality)


# ===========================================================================
# quality_below
# ===========================================================================

def test_quality_below_trips_when_window_full_mean_below():
    cond = quality_below(threshold=0.5, window=3)
    # All below threshold; mean = 0.2 < 0.5
    assert cond(_ok(quality=0.2)) is False   # window not full yet
    assert cond(_ok(quality=0.2)) is False
    assert cond(_ok(quality=0.2)) is True    # window full, mean=0.2 < 0.5


def test_quality_below_trips_on_mean_not_all():
    cond = quality_below(threshold=0.5, window=4)
    # scores: [0.8, 0.1, 0.1, 0.1] → mean = 0.275 < 0.5 → trips
    for score in [0.8, 0.1, 0.1]:
        assert cond(_ok(quality=score)) is False
    assert cond(_ok(quality=0.1)) is True


def test_quality_below_neutral_excluded_from_window():
    cond = quality_below(threshold=0.5, window=2)
    # quality=None calls should not fill the window
    for _ in range(10):
        assert cond(_ok(quality=None)) is False
    # Window is still empty; one real call doesn't fill window=2
    assert cond(_ok(quality=0.1)) is False


def test_quality_below_reset_clears_deque():
    cond = quality_below(threshold=0.5, window=2)
    cond(_ok(quality=0.1))
    cond(_ok(quality=0.1))  # this trips
    # after reset, window should be empty
    cond.reset()
    # two more calls needed to fill window again; first should not trip
    assert cond(_ok(quality=0.1)) is False


def test_quality_below_error_is_neutral():
    # Error record with quality=None — should not trigger quality condition
    cond = quality_below(threshold=0.5, window=2)
    for _ in range(10):
        result = cond(_err(quality=None))
        assert result is False


def test_quality_below_window_not_full_no_trip():
    cond = quality_below(threshold=0.5, window=5)
    # Only 4 calls with low quality — window=5 not yet full
    for _ in range(4):
        assert cond(_ok(quality=0.1)) is False


# ===========================================================================
# latency_above
# ===========================================================================

def test_latency_above_trips_when_all_exceed():
    cond = latency_above(threshold_ms=100.0, window=3)
    assert cond(_ok(latency_ms=200.0)) is False
    assert cond(_ok(latency_ms=150.0)) is False
    assert cond(_ok(latency_ms=300.0)) is True  # window full, all > 100


def test_latency_above_no_trip_if_window_not_full():
    cond = latency_above(threshold_ms=100.0, window=4)
    for _ in range(3):
        assert cond(_ok(latency_ms=200.0)) is False


def test_latency_above_no_trip_if_one_low():
    cond = latency_above(threshold_ms=100.0, window=3)
    cond(_ok(latency_ms=200.0))
    cond(_ok(latency_ms=50.0))   # one low latency
    result = cond(_ok(latency_ms=200.0))
    assert result is False  # not all > 100


# ===========================================================================
# error_rate_above
# ===========================================================================

def test_error_rate_above_correct_mean():
    # 3 errors, 1 success in window=4 → error rate = 0.75 > 0.5 → trips
    cond = error_rate_above(rate=0.5, window=4)
    cond(_err())
    cond(_err())
    cond(_err())
    result = cond(_ok())
    assert result is True


def test_error_rate_above_no_trip_below_rate():
    # 2 errors, 2 successes in window=4 → error rate = 0.5 which is NOT > 0.5
    cond = error_rate_above(rate=0.5, window=4)
    cond(_err())
    cond(_ok())
    cond(_err())
    result = cond(_ok())
    assert result is False


# ===========================================================================
# consecutive_failures
# ===========================================================================

def test_consecutive_failures_resets_on_success():
    cond = consecutive_failures(n=3)
    cond(_err())
    cond(_err())
    cond(_ok())   # success resets count
    cond(_err())
    result = cond(_err())  # only 2 consecutive failures
    assert result is False


def test_consecutive_failures_trips():
    cond = consecutive_failures(n=3)
    cond(_err())
    cond(_err())
    result = cond(_err())  # 3rd consecutive failure
    assert result is True


# ===========================================================================
# any_of
# ===========================================================================

def test_any_of_short_circuits():
    # First condition trips; second must NOT be called
    first = MagicMock(return_value=True)
    first.reset = MagicMock()
    second = MagicMock(return_value=False)
    second.reset = MagicMock()

    cond = any_of(first, second)
    record = _ok()
    result = cond(record)

    assert result is True
    first.assert_called_once_with(record)
    second.assert_not_called()


def test_any_of_trips_if_any_fires():
    # First does not fire, second fires
    first_cond = consecutive_failures(n=100)  # will never trip
    second_cond = consecutive_failures(n=1)

    cond = any_of(first_cond, second_cond)
    result = cond(_err())  # second fires
    assert result is True


def test_any_of_reset_propagates():
    first = MagicMock(return_value=False)
    first.reset = MagicMock()
    second = MagicMock(return_value=False)
    second.reset = MagicMock()

    cond = any_of(first, second)
    cond.reset()

    first.reset.assert_called_once()
    second.reset.assert_called_once()


# ===========================================================================
# all_of
# ===========================================================================

def test_all_of_no_short_circuit():
    # First condition returns True; second must ALSO be evaluated
    first = MagicMock(return_value=True)
    first.reset = MagicMock()
    second = MagicMock(return_value=True)
    second.reset = MagicMock()

    cond = all_of(first, second)
    record = _ok()
    result = cond(record)

    assert result is True
    first.assert_called_once_with(record)
    second.assert_called_once_with(record)  # must be called even though first is True


def test_all_of_requires_all():
    # Only first fires → all_of should NOT trip
    first_cond = consecutive_failures(n=1)
    second_cond = consecutive_failures(n=100)  # never trips

    cond = all_of(first_cond, second_cond)
    result = cond(_err())
    assert result is False


# ===========================================================================
# Validation
# ===========================================================================

def test_any_of_requires_2_conditions():
    with pytest.raises(ValueError):
        any_of(consecutive_failures(1))


def test_all_of_requires_2_conditions():
    with pytest.raises(ValueError):
        all_of(consecutive_failures(1))


# ===========================================================================
# reset() coverage for latency_above, error_rate_above, all_of
# ===========================================================================

def test_latency_above_reset_clears_window():
    cond = latency_above(threshold_ms=100.0, window=2)
    cond(_ok(latency_ms=200.0))
    cond(_ok(latency_ms=200.0))  # window full — would trip next call
    cond.reset()
    # after reset window is empty; one call can't fill window=2
    assert cond(_ok(latency_ms=200.0)) is False


def test_error_rate_above_reset_clears_window():
    cond = error_rate_above(rate=0.5, window=2)
    cond(_err())
    cond(_err())  # window full, mean=1.0 > 0.5 — would trip next call
    cond.reset()
    # after reset window is empty; one error can't fill window=2
    assert cond(_err()) is False


def test_all_of_reset_propagates():
    first = MagicMock(return_value=False)
    first.reset = MagicMock()
    second = MagicMock(return_value=False)
    second.reset = MagicMock()

    cond = all_of(first, second)
    cond.reset()

    first.reset.assert_called_once()
    second.reset.assert_called_once()
