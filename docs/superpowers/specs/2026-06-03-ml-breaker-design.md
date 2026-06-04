# ml-breaker v0.1 Design Spec
**Date:** 2026-06-03  
**Author:** Ritaban Bhattacharya  
**Status:** Approved

---

## Problem Statement

Standard circuit breakers (pybreaker, circuitbreaker) trip on exceptions and latency. ML pipelines fail softly — the service returns HTTP 200, latency is fine, but model quality has degraded (low-confidence outputs, poor embeddings, hallucinated content). No existing library catches this class of failure. ml-breaker opens the black box and lets engineers define quality-based trip conditions.

---

## Approach

A thin decorator over a `CircuitBreaker` class. Conditions are plain callables — no subclassing required. Quality signals flow via a `contextvars` side-channel (`report_quality`) with an optional `score_fn` shortcut for simple extractions. Zero mandatory dependencies beyond stdlib.

Rejected alternatives:
- **Listener/hook class hierarchy** (pybreaker-style): requires class boilerplate for every condition; composability is awkward.
- **Fluent builder API**: adds surface without adding capability over the decorator form.

---

## Public API

```python
from ml_breaker import (
    circuit_breaker,        # decorator factory
    report_quality,         # side-channel quality signal emitter
    quality_below,          # built-in condition
    latency_above,          # built-in condition
    error_rate_above,       # built-in condition
    consecutive_failures,   # built-in condition
    any_of, all_of,         # compositors
    CircuitBreaker,         # class for registry access + type hints
    CircuitBreakerOpen,     # exception raised when fallback="raise"
)
```

### Decorator Parameters

```python
@circuit_breaker(
    trip_on=quality_below(threshold=0.7, window=20, score_fn=None),
    fallback="raise",              # callable | any constant value | "raise"
    half_open_after=60,            # seconds before first probe attempt
    recovery_threshold=1,          # consecutive probes needed to close
    name=None,                     # registry key; defaults to qualified function name
    require_quality_signal=False,  # if True, missing report_quality counts as failure
    on_state_change=None,          # optional Callable[[str, State, State], None]
)
```

---

## Module Structure

```
ml_breaker/
    __init__.py       # re-exports only, no logic
    _breaker.py       # CircuitBreaker class + state machine
    _conditions.py    # built-in conditions + any_of / all_of
    _context.py       # contextvars for report_quality
    _registry.py      # global {name → CircuitBreaker} dict
    _metrics.py       # optional Prometheus hook (no mandatory dep)
```

Zero mandatory dependencies. `prometheus_client` is imported inside `_metrics.py` only if the hook is explicitly activated, guarded by `try/except ImportError`.

---

## State Machine

### States
- **CLOSED** — normal operation; all calls pass through; conditions evaluated after each call.
- **OPEN** — degraded; all calls use the fallback immediately.
- **HALF_OPEN** — trial; one probe call passes through; all concurrent calls still use fallback.

### Transitions

```
CLOSED ──(condition trips)──► OPEN ──(half_open_after seconds)──► HALF_OPEN
  ▲                                                                     │
  └──────(recovery_threshold probes pass)──────────────────────────────┘
                                               │
  OPEN ◄────────(any probe fails)──────────────┘
```

### Rules
- **CLOSED → OPEN**: `trip_on` evaluates to `True` after a call completes. Transition is atomic under a `threading.RLock`.
- **OPEN → HALF_OPEN**: First call arriving after `half_open_after` seconds is promoted to a probe. Concurrent calls during HALF_OPEN continue using the fallback.
- **HALF_OPEN → CLOSED**: `recovery_threshold` consecutive probes pass. All condition windows reset.
- **HALF_OPEN → OPEN**: Any probe fails (exception or condition trips). `half_open_after` timer resets.

### Thread Safety
One `threading.RLock` per `CircuitBreaker` instance guards all state reads and writes. Condition windows use `collections.deque(maxlen=window)`. The lock covers the full read-evaluate-transition sequence atomically.

---

## Condition Protocol

Any callable matching `(record: CallRecord) -> bool` is a valid `trip_on` value.

```python
@dataclass
class CallRecord:
    latency_ms: float
    error: Exception | None      # None on success
    quality: float | None        # None if report_quality was never called
```

### Built-in Conditions

```python
quality_below(threshold=0.7, window=20, score_fn=None)   # → Condition
latency_above(threshold_ms=2000, window=20)               # → Condition
error_rate_above(rate=0.5, window=20)                     # → Condition
consecutive_failures(n=5)                                 # → Condition
```

`window` is a **call count**, not a time window. Each condition owns its own `deque(maxlen=window)` — independent state, independently tunable.

### Compositors

```python
trip_on=any_of(quality_below(0.7, window=20), latency_above(2000, window=10))
trip_on=all_of(error_rate_above(0.3, window=50), consecutive_failures(3))
```

- `any_of` short-circuits on first `True`.
- `all_of` requires all conditions to return `True`.
- Each inner condition maintains its own independent window.
- Both accept 2+ conditions.

---

## Quality Signal Flow

### Primary: `report_quality` side-channel
```python
@circuit_breaker(trip_on=quality_below(threshold=0.7, window=20), ...)
def call_reranker(query, candidates):
    result = reranker_model(query, candidates)
    report_quality(result.confidence)   # writes to ContextVar
    return result                       # return type unchanged
```

### Shortcut: `score_fn` for simple extractions
```python
@circuit_breaker(
    trip_on=quality_below(threshold=0.7, window=20, score_fn=lambda r: r.confidence),
    ...
)
def call_reranker(query, candidates):
    return reranker_model(query, candidates)
```

### Resolution order
1. `report_quality` wins if called (explicit beats implicit).
2. `score_fn` applied to return value if no `report_quality` call.
3. If neither: `quality=None` in `CallRecord`.
   - `require_quality_signal=False` (default): call is quality-neutral, excluded from window.
   - `require_quality_signal=True`: call counts as a quality failure.

`report_quality` writes to a `ContextVar` scoped to the current call. The circuit breaker reads and clears it after the wrapped function returns.

---

## Fallback

Three forms:

```python
fallback=lightweight_model    # callable — called with same (*args, **kwargs)
fallback="cached response"    # constant — any non-callable value returned as-is
fallback="raise"              # default — raises CircuitBreakerOpen
```

`CircuitBreakerOpen` carries circuit metadata:

```python
except CircuitBreakerOpen as e:
    print(e.name, e.state, e.trip_count)
```

The fallback callable is not circuit-broken by ml-breaker. Wrapping the fallback in its own `@circuit_breaker` is the caller's responsibility.

---

## Registry & State Inspection

Every circuit breaker registers itself globally on creation. Names default to the function's qualified name (`module.function`).

```python
cb = CircuitBreaker.get("call_reranker")
cb.state          # State.CLOSED | State.OPEN | State.HALF_OPEN
cb.trip_count     # int
cb.last_trip_at   # float | None  (Unix timestamp)
cb.reset()        # force CLOSED — useful in tests

CircuitBreaker.all()  # dict[str, CircuitBreaker]
```

### Shared circuit state across functions

```python
@circuit_breaker(name="reranker", trip_on=quality_below(0.7), ...)
def call_reranker_v1(query, candidates): ...

@circuit_breaker(name="reranker", ...)   # shares CircuitBreaker instance
def call_reranker_v2(query, candidates): ...
```

When two decorators share a `name`, they share the same `CircuitBreaker` instance from the registry.

---

## Metrics Hook

### Prometheus (optional)

```python
from ml_breaker.metrics import PrometheusMetrics
PrometheusMetrics.register()   # one call at app startup; attaches to all breakers
```

Raises a clear `ImportError` with install instructions if `prometheus_client` is absent.

| Metric | Type | Labels |
|---|---|---|
| `ml_breaker_state` | Gauge (0/1/2) | `name` |
| `ml_breaker_trip_total` | Counter | `name` |
| `ml_breaker_call_total` | Counter | `name`, `outcome` (success/fallback/error) |
| `ml_breaker_quality_score` | Histogram | `name` |
| `ml_breaker_latency_ms` | Histogram | `name` |

### Custom hook (no dependency)

```python
@circuit_breaker(
    trip_on=quality_below(0.7),
    on_state_change=lambda name, old, new: logger.warning(f"{name}: {old}→{new}")
)
def call_reranker(...): ...
```

---

## v0.2 Scope (out of scope for this spec)

- Async support (`async def` decorated functions)
- Redis-backed distributed state
- Built-in quality metrics for embeddings (cosine similarity drift) and softmax outputs (entropy-based confidence)

---

## Naming & PyPI

- Package name: `ml-breaker` — confirmed available on PyPI as of 2026-06-03
- Install: `pip install ml-breaker`
- Import: `import ml_breaker` or `from ml_breaker import circuit_breaker`
- No conflicts with `pybreaker`, `circuitbreaker`, `aiobreaker`, `pycircuitbreaker`, `purgatory-circuitbreaker`
