"""Tests for ml_breaker._breaker — CircuitBreaker state machine."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

import ml_breaker._registry as _registry
from ml_breaker import CircuitBreaker, CircuitBreakerOpen, State, circuit_breaker
from ml_breaker._conditions import consecutive_failures, quality_below
from ml_breaker._context import report_quality


# ---------------------------------------------------------------------------
# 1. CLOSED — normal call passes through
# ---------------------------------------------------------------------------

def test_closed_normal_call():
    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise")
    def add(a, b):
        return a + b

    result = add(1, 2)
    assert result == 3
    assert add.breaker.state == State.CLOSED


# ---------------------------------------------------------------------------
# 2. Trips to OPEN; subsequent calls return fallback without invoking primary
# ---------------------------------------------------------------------------

def test_trips_to_open():
    call_count = {"n": 0}

    @circuit_breaker(trip_on=consecutive_failures(2), fallback=0)
    def flaky():
        call_count["n"] += 1
        raise RuntimeError("boom")

    # Two failures trip the breaker
    for _ in range(2):
        try:
            flaky()
        except RuntimeError:
            pass

    assert flaky.breaker.state == State.OPEN

    # Next call should return fallback, NOT call the primary function
    count_before = call_count["n"]
    result = flaky()
    assert result == 0
    assert call_count["n"] == count_before  # primary not called


# ---------------------------------------------------------------------------
# 3. OPEN — callable fallback is called with the same args
# ---------------------------------------------------------------------------

def test_open_fallback_callable():
    received = {}

    def fb(*args, **kwargs):
        received["args"] = args
        received["kwargs"] = kwargs
        return "fallback_value"

    @circuit_breaker(trip_on=consecutive_failures(1), fallback=fb)
    def fn(x, y=10):
        raise RuntimeError("fail")

    try:
        fn(5, y=20)
    except RuntimeError:
        pass

    assert fn.breaker.state == State.OPEN
    result = fn(5, y=20)
    assert result == "fallback_value"
    assert received["args"] == (5,)
    assert received["kwargs"] == {"y": 20}


# ---------------------------------------------------------------------------
# 4. OPEN — constant fallback returns the constant
# ---------------------------------------------------------------------------

def test_open_fallback_constant():
    @circuit_breaker(trip_on=consecutive_failures(1), fallback="cached")
    def fn():
        raise RuntimeError("fail")

    try:
        fn()
    except RuntimeError:
        pass

    assert fn.breaker.state == State.OPEN
    assert fn() == "cached"


# ---------------------------------------------------------------------------
# 5. OPEN — fallback="raise" raises CircuitBreakerOpen with correct attributes
# ---------------------------------------------------------------------------

def test_open_raises_circuit_breaker_open():
    @circuit_breaker(trip_on=consecutive_failures(1), fallback="raise", name="test_open_raises")
    def fn():
        raise RuntimeError("fail")

    # When the breaker trips on the SAME call that caused the trip, it immediately
    # resolves the fallback — so if fallback="raise", CircuitBreakerOpen is raised
    # on that triggering call itself.
    with pytest.raises(CircuitBreakerOpen) as exc_info:
        fn()

    err = exc_info.value
    assert err.name == "test_open_raises"
    assert err.state == State.OPEN
    assert err.trip_count == 1


# ---------------------------------------------------------------------------
# 6. OPEN → HALF_OPEN after elapsed time
# ---------------------------------------------------------------------------

def test_open_to_half_open():
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        @circuit_breaker(
            trip_on=consecutive_failures(1),
            fallback=None,  # use None so trip call doesn't raise
            half_open_after=60.0,
            recovery_threshold=5,  # high enough so one probe doesn't close
            name="test_open_to_half_open",
        )
        def fn():
            raise RuntimeError("fail")

        # Trip the breaker (circuit_breaker with fallback=None returns None instead of raising)
        # The trip call: fn raises RuntimeError, tripped=True, so _resolve_fallback returns None
        result = fn()
        assert result is None
        assert fn.breaker.state == State.OPEN

        # Simulate time passing beyond half_open_after
        call_times[0] = 100.0

    _registry.clear()

    call_times2 = [0.0]

    def mock_monotonic2():
        return call_times2[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic2):
        @circuit_breaker(
            trip_on=consecutive_failures(1),
            fallback=None,
            half_open_after=60.0,
            recovery_threshold=5,  # high enough so one probe doesn't close
            name="test_open_to_half_open2",
        )
        def fn2():
            pass  # succeeds

        # Manually set breaker to OPEN to test transition
        breaker = fn2.breaker
        with breaker._lock:
            breaker._state = State.OPEN
            breaker._last_trip_at = 0.0

        call_times2[0] = 100.0

        fn2()  # should transition to HALF_OPEN and succeed as probe
        assert breaker.state == State.HALF_OPEN


# ---------------------------------------------------------------------------
# 7. HALF_OPEN → CLOSED after recovery_threshold successful probes
# ---------------------------------------------------------------------------

def test_half_open_probe_success_closes():
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        @circuit_breaker(
            trip_on=consecutive_failures(3),
            fallback="raise",
            half_open_after=60.0,
            recovery_threshold=2,
            name="test_half_open_success",
        )
        def fn():
            return "ok"

        breaker = fn.breaker

        # Force OPEN state directly
        with breaker._lock:
            breaker._state = State.OPEN
            breaker._trip_count = 1
            breaker._last_trip_at = 0.0

        call_times[0] = 100.0

        # First successful probe → transitions OPEN→HALF_OPEN; probe_successes=1
        result1 = fn()
        assert result1 == "ok"
        assert breaker.state == State.HALF_OPEN

        # Second successful probe → HALF_OPEN→CLOSED (recovery_threshold=2)
        result2 = fn()
        assert result2 == "ok"
        assert breaker.state == State.CLOSED

        # Verify condition windows reset (trip_on.reset was called)
        assert breaker._trip_on._count == 0


# ---------------------------------------------------------------------------
# 8. HALF_OPEN — failed probe → back to OPEN, timer resets
# ---------------------------------------------------------------------------

def test_half_open_probe_failure_reopens():
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        @circuit_breaker(
            trip_on=consecutive_failures(3),
            fallback="raise",
            half_open_after=60.0,
            recovery_threshold=2,
            name="test_half_open_failure",
        )
        def fn():
            raise RuntimeError("probe fail")

        breaker = fn.breaker

        # Force OPEN state
        with breaker._lock:
            breaker._state = State.OPEN
            breaker._trip_count = 1
            breaker._last_trip_at = 0.0

        call_times[0] = 100.0

        # Probe fails → back to OPEN
        try:
            fn()
        except RuntimeError:
            pass

        assert breaker.state == State.OPEN
        # Timer should have been reset (last_trip_at updated to current mock time)
        assert breaker._last_trip_at == 100.0


# ---------------------------------------------------------------------------
# 9. on_state_change callback fires with correct args on each transition
# ---------------------------------------------------------------------------

def test_on_state_change_fires():
    transitions = []

    def cb(name, old_state, new_state):
        transitions.append((name, old_state, new_state))

    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        @circuit_breaker(
            trip_on=consecutive_failures(1),
            fallback=None,  # use None so the trip call doesn't raise
            half_open_after=60.0,
            recovery_threshold=1,
            name="test_cb_fires",
            on_state_change=cb,
        )
        def fn():
            raise RuntimeError("fail")

        @circuit_breaker(
            trip_on=consecutive_failures(1),
            fallback=None,
            half_open_after=60.0,
            recovery_threshold=1,
            name="test_cb_fires_success",
            on_state_change=cb,
        )
        def fn_ok():
            return "ok"

        # Trip CLOSED → OPEN (trip call returns fallback=None, not RuntimeError)
        fn()

        assert len(transitions) == 1
        assert transitions[0] == ("test_cb_fires", State.CLOSED, State.OPEN)

        # Simulate half_open transition (OPEN → HALF_OPEN) and recovery (HALF_OPEN → CLOSED)
        # Use fn_ok breaker manually
        breaker_ok = fn_ok.breaker
        with breaker_ok._lock:
            breaker_ok._state = State.OPEN
            breaker_ok._trip_count = 1
            breaker_ok._last_trip_at = 0.0

        call_times[0] = 100.0
        fn_ok()  # triggers OPEN→HALF_OPEN then HALF_OPEN→CLOSED (recovery_threshold=1)

        assert ("test_cb_fires_success", State.OPEN, State.HALF_OPEN) in transitions
        assert ("test_cb_fires_success", State.HALF_OPEN, State.CLOSED) in transitions


# ---------------------------------------------------------------------------
# 10. on_state_change exception does not propagate
# ---------------------------------------------------------------------------

def test_on_state_change_exception_does_not_propagate():
    def bad_cb(name, old, new):
        raise ValueError("callback error!")

    @circuit_breaker(
        trip_on=consecutive_failures(1),
        fallback=0,
        name="test_cb_exception",
        on_state_change=bad_cb,
    )
    def fn():
        raise RuntimeError("fail")

    # Should not raise ValueError from the callback
    try:
        fn()
    except RuntimeError:
        pass  # original error propagates normally when CLOSED

    # Next call returns fallback (breaker is now open) without raising callback error
    result = fn()
    assert result == 0


# ---------------------------------------------------------------------------
# 11. Callable fallback receives original positional + keyword args
# ---------------------------------------------------------------------------

def test_fallback_receives_original_args():
    received = {}

    def fb(x, y, z=99):
        received["x"] = x
        received["y"] = y
        received["z"] = z
        return "fb"

    @circuit_breaker(trip_on=consecutive_failures(1), fallback=fb)
    def fn(x, y, z=99):
        raise RuntimeError("fail")

    try:
        fn(1, 2, z=3)
    except RuntimeError:
        pass

    fn(1, 2, z=3)
    assert received == {"x": 1, "y": 2, "z": 3}


# ---------------------------------------------------------------------------
# 12. reset() forces CLOSED, trip_count=0
# ---------------------------------------------------------------------------

def test_reset_forces_closed():
    @circuit_breaker(trip_on=consecutive_failures(1), fallback="raise", name="test_reset")
    def fn():
        raise RuntimeError("fail")

    # When the trip condition fires, fallback="raise" means CircuitBreakerOpen is raised
    # on the very same call that triggered the trip.
    try:
        fn()
    except CircuitBreakerOpen:
        pass

    assert fn.breaker.state == State.OPEN
    assert fn.breaker.trip_count == 1

    fn.breaker.reset()

    assert fn.breaker.state == State.CLOSED
    assert fn.breaker.trip_count == 0


# ---------------------------------------------------------------------------
# 13. fn.breaker attribute is a CircuitBreaker instance
# ---------------------------------------------------------------------------

def test_breaker_attribute_on_wrapper():
    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise")
    def fn():
        return 42

    assert hasattr(fn, "breaker")
    assert isinstance(fn.breaker, CircuitBreaker)


# ---------------------------------------------------------------------------
# 14. Two fns with same name share one CircuitBreaker; trip via fn1, fn2 uses fallback
# ---------------------------------------------------------------------------

def test_named_breakers_share_state():
    # The FIRST registration owns the breaker config (trip_on, fallback, etc.).
    # The second decorator retrieves and reuses the existing breaker instance.
    @circuit_breaker(trip_on=consecutive_failures(1), fallback="shared_fallback", name="shared_breaker")
    def fn1():
        raise RuntimeError("fn1 fail")

    @circuit_breaker(trip_on=consecutive_failures(1), fallback="shared_fallback", name="shared_breaker")
    def fn2():
        return "fn2 result"

    # fn1 and fn2 must share the same breaker instance
    assert fn1.breaker is fn2.breaker

    # Trip via fn1 (the tripping call resolves the fallback = "shared_fallback")
    result = fn1()
    assert result == "shared_fallback"

    assert fn1.breaker.state == State.OPEN

    # fn2 uses the same (open) breaker → fallback
    result2 = fn2()
    assert result2 == "shared_fallback"


# ---------------------------------------------------------------------------
# 15. Thread safety — 20 threads × 50 calls; state always valid State enum
# ---------------------------------------------------------------------------

def test_thread_safety():
    # Use a trip condition that trips after 10 consecutive failures
    @circuit_breaker(
        trip_on=consecutive_failures(10),
        fallback=None,
        half_open_after=0.001,  # very short so half-open transitions happen
        recovery_threshold=2,
        name="test_thread_safety",
    )
    def fn(fail=False):
        if fail:
            raise RuntimeError("thread fail")
        return "ok"

    invalid_states = []
    errors = []

    def worker():
        for i in range(50):
            try:
                # alternate between failing and succeeding
                fn(fail=(i % 3 == 0))
            except (RuntimeError, CircuitBreakerOpen):
                pass
            except Exception as e:
                errors.append(e)

            # Check state is always valid
            s = fn.breaker.state
            if not isinstance(s, State):
                invalid_states.append(s)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Unexpected errors: {errors}"
    assert not invalid_states, f"Invalid states encountered: {invalid_states}"


# ---------------------------------------------------------------------------
# 16. last_trip_at is set after a trip (covers _breaker.py L72-73)
# ---------------------------------------------------------------------------

def test_last_trip_at_set_on_trip():
    @circuit_breaker(trip_on=consecutive_failures(1), fallback=0, name="test_last_trip_at")
    def fn():
        raise RuntimeError("fail")

    assert fn.breaker.last_trip_at is None
    fn()  # trips (fallback=0 so no raise); last_trip_at must be set now
    assert fn.breaker.last_trip_at is not None


# ---------------------------------------------------------------------------
# 17. HALF_OPEN: condition trips (no error) → fallback returned (covers L136)
# ---------------------------------------------------------------------------

def test_half_open_condition_trip_without_error_returns_fallback():
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
        @circuit_breaker(
            trip_on=quality_below(threshold=0.5, window=1),
            fallback="quality_fallback",
            half_open_after=60.0,
            recovery_threshold=2,
            name="test_halfopen_cond_trip",
        )
        def fn():
            report_quality(0.1)   # always low quality; no exception
            return "model_result"

        breaker = fn.breaker

        # Force OPEN
        with breaker._lock:
            breaker._state = State.OPEN
            breaker._trip_count = 1
            breaker._last_trip_at = 0.0

        call_times[0] = 100.0

        # Probe: fn returns cleanly but quality condition trips → fallback, state back to OPEN
        result = fn()
        assert result == "quality_fallback"
        assert breaker.state == State.OPEN


# ---------------------------------------------------------------------------
# 18. CircuitBreaker.get() classmethod (covers _breaker.py L193-195)
# ---------------------------------------------------------------------------

def test_circuitbreaker_get():
    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise", name="test_cb_get")
    def fn():
        return "ok"

    cb = CircuitBreaker.get("test_cb_get")
    assert cb is fn.breaker


# ---------------------------------------------------------------------------
# 19. CircuitBreaker.all() classmethod (covers _breaker.py L199-201 + _registry.py L61)
# ---------------------------------------------------------------------------

def test_circuitbreaker_all():
    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise", name="test_cb_all_a")
    def fn1():
        return "ok"

    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise", name="test_cb_all_b")
    def fn2():
        return "ok"

    all_breakers = CircuitBreaker.all()
    assert "test_cb_all_a" in all_breakers
    assert "test_cb_all_b" in all_breakers
    assert all_breakers["test_cb_all_a"] is fn1.breaker


# ---------------------------------------------------------------------------
# 20. Registering a different instance under an existing name raises ValueError
#     (covers _registry.py L25-31)
# ---------------------------------------------------------------------------

def test_registry_duplicate_name_raises():
    import ml_breaker._registry as reg

    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise", name="test_dup_reg")
    def fn():
        return "ok"

    other = CircuitBreaker(
        trip_on=consecutive_failures(3),
        fallback="raise",
        half_open_after=60,
        recovery_threshold=2,
        name="test_dup_reg",
        require_quality_signal=False,
        on_state_change=None,
    )
    with pytest.raises(ValueError, match="test_dup_reg"):
        reg.register("test_dup_reg", other)


# ---------------------------------------------------------------------------
# 21. ValueError raised for half_open_after <= 0 (Fix 1)
# ---------------------------------------------------------------------------

def test_invalid_half_open_after_raises():
    with pytest.raises(ValueError, match="half_open_after"):
        CircuitBreaker(
            trip_on=consecutive_failures(1),
            fallback="raise",
            half_open_after=0,
            recovery_threshold=1,
            name="test_invalid_half_open",
            require_quality_signal=False,
            on_state_change=None,
        )


# ---------------------------------------------------------------------------
# 22. ValueError raised for recovery_threshold < 1 (Fix 1)
# ---------------------------------------------------------------------------

def test_invalid_recovery_threshold_raises():
    with pytest.raises(ValueError, match="recovery_threshold"):
        CircuitBreaker(
            trip_on=consecutive_failures(1),
            fallback="raise",
            half_open_after=60,
            recovery_threshold=0,
            name="test_invalid_recovery",
            require_quality_signal=False,
            on_state_change=None,
        )


# ---------------------------------------------------------------------------
# 23. str(CircuitBreakerOpen) contains name and trip_count (Fix 2)
# ---------------------------------------------------------------------------

def test_circuit_breaker_open_str():
    exc = CircuitBreakerOpen(name="my_model", state=State.OPEN, trip_count=3)
    s = str(exc)
    assert "my_model" in s
    assert "3" in s


# ---------------------------------------------------------------------------
# 24. WARNING logged when breaker opens (default logging)
# ---------------------------------------------------------------------------

def test_open_transition_emits_warning(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="ml_breaker"):
        @circuit_breaker(trip_on=consecutive_failures(1), fallback=0, name="test_log_open")
        def fn():
            raise RuntimeError("fail")

        fn()  # trips; fallback=0 so no raise

    assert any("test_log_open" in r.message and "opened" in r.message
               for r in caplog.records)
    assert any(r.levelno == logging.WARNING for r in caplog.records)


# ---------------------------------------------------------------------------
# 25. INFO logged on HALF_OPEN and CLOSED transitions
# ---------------------------------------------------------------------------

def test_async_function_raises_type_error():
    with pytest.raises(TypeError, match="async"):
        @circuit_breaker(trip_on=consecutive_failures(1), fallback="raise")
        async def async_fn():
            pass


def test_circuit_breaker_repr():
    @circuit_breaker(trip_on=consecutive_failures(3), fallback="raise", name="test_repr")
    def fn():
        return "ok"

    r = repr(fn.breaker)
    assert "test_repr" in r
    assert "closed" in r
    assert "trips=0" in r


def test_halfopen_and_closed_transitions_emit_info(caplog):
    import logging
    call_times = [0.0]

    def mock_monotonic():
        return call_times[0]

    with caplog.at_level(logging.INFO, logger="ml_breaker"):
        with patch("ml_breaker._breaker.time.monotonic", side_effect=mock_monotonic):
            @circuit_breaker(
                trip_on=consecutive_failures(1),
                fallback=None,
                half_open_after=60.0,
                recovery_threshold=1,
                name="test_log_transitions",
            )
            def fn():
                pass

            breaker = fn.breaker
            with breaker._lock:
                breaker._state = State.OPEN
                breaker._trip_count = 1
                breaker._last_trip_at = 0.0

            call_times[0] = 100.0
            fn()  # OPEN→HALF_OPEN→CLOSED (recovery_threshold=1)

    messages = [r.message for r in caplog.records]
    assert any("probing" in m and "test_log_transitions" in m for m in messages)
    assert any("closed" in m and "test_log_transitions" in m for m in messages)
