"""Core circuit breaker state machine for ml-breaker."""

import enum
import functools
import inspect
import logging
import threading
import time
from typing import Any, Callable, Optional

from ml_breaker._context import _consume_quality
from ml_breaker._conditions import CallRecord, Condition

_log = logging.getLogger("ml_breaker")


class State(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpen(Exception):
    """Raised when a breaker is open and its fallback is the "raise" sentinel."""

    def __init__(self, name: str, state: State, trip_count: int):
        self.name = name
        self.state = state
        self.trip_count = trip_count
        super().__init__(
            f"Circuit breaker '{name}' is {state.value} (tripped {trip_count} times)"
        )

    def __str__(self) -> str:
        return (
            f"CircuitBreaker '{self.name}' is OPEN "
            f"(tripped {self.trip_count} times)"
        )


class CircuitBreaker:
    def __init__(
        self,
        trip_on: Condition,
        fallback,
        half_open_after: float,
        recovery_threshold: int,
        name: str,
        require_quality_signal: bool,
        on_state_change,
    ):
        if half_open_after <= 0:
            raise ValueError(f"half_open_after must be > 0, got {half_open_after}")
        if recovery_threshold < 1:
            raise ValueError(f"recovery_threshold must be >= 1, got {recovery_threshold}")
        self._trip_on = trip_on
        self._fallback = fallback
        self._half_open_after = half_open_after
        self._recovery_threshold = recovery_threshold
        self.name = name
        self._require_quality_signal = require_quality_signal
        self._on_state_change = on_state_change
        self._lock = threading.RLock()
        self._state = State.CLOSED
        self._trip_count = 0
        self._last_trip_at: Optional[float] = None
        self._probe_successes = 0
        self._metrics_hook = None  # set by PrometheusMetrics.register()

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    @property
    def trip_count(self) -> int:
        with self._lock:
            return self._trip_count

    @property
    def last_trip_at(self) -> Optional[float]:
        with self._lock:
            return self._last_trip_at

    # ------------------------------------------------------------------ #
    # Core call path
    # ------------------------------------------------------------------ #
    def call(self, fn, score_fn, args, kwargs) -> Any:
        with self._lock:
            was_state = self._state

            # 1. Check current state.
            if self._state == State.OPEN:
                elapsed = time.monotonic() - (self._last_trip_at or 0.0)
                if elapsed >= self._half_open_after:
                    self._transition(State.HALF_OPEN)
                    was_state = State.HALF_OPEN
                else:
                    return self._resolve_fallback(fn, args, kwargs)
            # CLOSED and HALF_OPEN both fall through to executing the function.

            # 2. Execute the function (still holding the lock).
            t0 = time.monotonic()
            try:
                result = fn(*args, **kwargs)
                error = None
            except Exception as e:  # noqa: BLE001 - record any failure
                result = None
                error = e
            latency_ms = (time.monotonic() - t0) * 1000

            # 3. Resolve quality signal.
            quality = _consume_quality()
            if quality is None and score_fn is not None and error is None:
                try:
                    quality = float(score_fn(result))
                except Exception:  # noqa: BLE001 - scoring is best-effort
                    quality = None
            if quality is None and self._require_quality_signal:
                quality = float("-inf")  # treat missing signal as quality failure

            # 4. Build record and evaluate condition.
            record = CallRecord(latency_ms, error, quality)
            tripped = self._trip_on(record)

            # 5. Update metrics hook (if set).
            if self._metrics_hook:  # pragma: no cover
                outcome = "error" if error else "success"
                self._metrics_hook("call", self.name, outcome, quality, latency_ms)

            # 6. State transitions.
            if was_state == State.CLOSED:
                if tripped:
                    self._transition(State.OPEN)
                    return self._resolve_fallback(fn, args, kwargs)
                elif error:
                    raise error
                else:
                    return result

            # was_state == State.HALF_OPEN
            if tripped or error is not None:
                self._transition(State.OPEN)
                if error:
                    raise error
                return self._resolve_fallback(fn, args, kwargs)
            else:
                self._probe_successes += 1
                if self._probe_successes >= self._recovery_threshold:
                    self._transition(State.CLOSED)
                return result

    # ------------------------------------------------------------------ #
    # Transitions / fallback / reset
    # ------------------------------------------------------------------ #
    def _transition(self, new_state: State) -> None:
        old_state = self._state
        self._state = new_state

        if new_state == State.OPEN:
            self._trip_count += 1
            self._last_trip_at = time.monotonic()
            self._probe_successes = 0
            _log.warning(
                "Circuit breaker '%s' opened (trip #%d)", self.name, self._trip_count
            )
        elif new_state == State.HALF_OPEN:
            _log.info("Circuit breaker '%s' probing (half-open)", self.name)
        elif new_state == State.CLOSED:
            self._probe_successes = 0
            self._trip_on.reset()
            _log.info("Circuit breaker '%s' closed", self.name)

        if self._on_state_change and old_state != new_state:
            try:
                self._on_state_change(self.name, old_state, new_state)
            except Exception:  # noqa: BLE001 - callback errors must not propagate
                logging.getLogger(__name__).warning(
                    "on_state_change callback raised for breaker '%s'",
                    self.name,
                    exc_info=True,
                )

        if self._metrics_hook:  # pragma: no cover
            self._metrics_hook("state_change", self.name, new_state)

    def _resolve_fallback(self, fn, args, kwargs) -> Any:
        if self._fallback == "raise":
            raise CircuitBreakerOpen(self.name, self._state, self._trip_count)
        elif callable(self._fallback):
            return self._fallback(*args, **kwargs)
        else:
            return self._fallback

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker({self.name!r}, state={self.state.value}, "
            f"trips={self.trip_count})"
        )

    def reset(self) -> None:
        """Force the breaker back to CLOSED (intended for tests)."""
        with self._lock:
            self._state = State.CLOSED
            self._trip_count = 0
            self._last_trip_at = None
            self._probe_successes = 0
            self._trip_on.reset()

    # ------------------------------------------------------------------ #
    # Class-level registry accessors
    # ------------------------------------------------------------------ #
    @classmethod
    def get(cls, name: str) -> "CircuitBreaker":
        from ml_breaker._registry import get as registry_get

        return registry_get(name)

    @classmethod
    def all(cls) -> dict:
        from ml_breaker._registry import all as registry_all

        return registry_all()


def _extract_score_fn(condition):
    """Walk the condition tree to find a score_fn from a quality_below node."""
    if hasattr(condition, "score_fn"):
        return condition.score_fn
    if hasattr(condition, "_conditions"):
        for child in condition._conditions:
            fn = _extract_score_fn(child)
            if fn is not None:
                return fn  # pragma: no cover
    return None


def circuit_breaker(
    trip_on: Condition,
    fallback="raise",
    half_open_after: float = 60,
    recovery_threshold: int = 2,
    name: Optional[str] = None,
    require_quality_signal: bool = False,
    on_state_change: Optional[Callable[[str, State, State], None]] = None,
):
    """Decorator factory wrapping a callable with a circuit breaker."""

    def decorator(fn):
        if inspect.iscoroutinefunction(fn):
            raise TypeError(
                f"@circuit_breaker does not support async functions (got {fn.__qualname__!r}). "
                "Async support is planned for v0.2."
            )

        resolved_name = name or f"{fn.__module__}.{fn.__qualname__}"

        score_fn = _extract_score_fn(trip_on)

        from ml_breaker import _registry

        try:
            breaker = _registry.get(resolved_name)
        except KeyError:
            breaker = CircuitBreaker(
                trip_on=trip_on,
                fallback=fallback,
                half_open_after=half_open_after,
                recovery_threshold=recovery_threshold,
                name=resolved_name,
                require_quality_signal=require_quality_signal,
                on_state_change=on_state_change,
            )
            _registry.register(resolved_name, breaker)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return breaker.call(fn, score_fn, args, kwargs)

        wrapper.breaker = breaker  # attach for inspection
        return wrapper

    return decorator
