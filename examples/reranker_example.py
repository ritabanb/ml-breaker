"""
ml-breaker examples: quality-aware circuit breaking for a mock reranker.

Shows:
1. quality_below with report_quality side-channel
2. quality_below with score_fn shortcut
3. any_of(latency_above, quality_below)
4. Fallback as callable, constant, and "raise"
5. State inspection via .breaker attribute
"""

import time as _time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml_breaker import (
    circuit_breaker,
    report_quality,
    quality_below,
    latency_above,
    any_of,
    CircuitBreakerOpen,
    State,
)
from ml_breaker._conditions import consecutive_failures
import ml_breaker._registry as _registry


def mock_reranker(query: str, candidates: list, quality: float = 0.9) -> dict:
    """Simulates a reranker that returns ranked results with a confidence score."""
    _time.sleep(0.001)  # simulate small latency
    return {"ranked": sorted(candidates, reverse=True), "confidence": quality}


# ---------------------------------------------------------------------------
# Demo 1: report_quality side-channel
# ---------------------------------------------------------------------------

def demo_report_quality():
    _registry.clear()
    print("\n=== Demo 1: report_quality side-channel ===")

    state_changes = []

    @circuit_breaker(
        trip_on=quality_below(threshold=0.7, window=5),
        fallback={"ranked": [], "confidence": 0.0, "source": "fallback"},
        half_open_after=0.05,
        recovery_threshold=2,
        name="reranker_v1",
        on_state_change=lambda name, old, new: state_changes.append(
            (name, old.value, new.value)
        ),
    )
    def call_reranker_v1(query, candidates, quality=0.9):
        result = mock_reranker(query, candidates, quality=quality)
        report_quality(result["confidence"])
        return result

    candidates = ["doc_a", "doc_b", "doc_c"]

    # Calls 1-5: healthy quality — fills the window with good scores
    for i in range(5):
        r = call_reranker_v1("query", candidates, quality=0.85)
        print(
            f"  Call {i+1}: confidence={r['confidence']:.2f}, "
            f"state={call_reranker_v1.breaker.state.value}"
        )

    # Calls 6-10: quality degrades (below 0.7) — each call replaces one good score
    # with a bad one; trip fires once the rolling mean over the full window < 0.7
    print("  [quality degrades after call 5]")
    for i in range(5):
        r = call_reranker_v1("query", candidates, quality=0.4)
        state = call_reranker_v1.breaker.state.value
        source = "fallback" if "source" in r else "model"
        confidence = r.get("confidence", "?")
        print(
            f"  Call {i+6}: confidence={confidence:.2f}, "
            f"state={state}, source={source}"
        )

    print(f"  State changes: {state_changes}")
    print(f"  trip_count={call_reranker_v1.breaker.trip_count}")

    # Inspection
    cb = call_reranker_v1.breaker
    print(f"\n=== Inspection (Demo 1) ===")
    print(f"  name:         {cb.name}")
    print(f"  state:        {cb.state.value}")
    print(f"  trip_count:   {cb.trip_count}")
    print(f"  last_trip_at: {cb.last_trip_at}")


# ---------------------------------------------------------------------------
# Demo 2: score_fn shortcut
# ---------------------------------------------------------------------------

def demo_score_fn():
    _registry.clear()
    print("\n=== Demo 2: score_fn shortcut ===")

    @circuit_breaker(
        trip_on=quality_below(
            threshold=0.7,
            window=3,
            score_fn=lambda r: r["confidence"],
        ),
        fallback="no_results",
        half_open_after=0.05,
        recovery_threshold=1,
        name="reranker_v2",
    )
    def call_reranker_v2(query, candidates, quality=0.9):
        return mock_reranker(query, candidates, quality=quality)

    candidates = ["doc_a", "doc_b"]
    # 3 low-quality calls fill the window; on the 3rd the breaker trips
    for i in range(3):
        r = call_reranker_v2("query", candidates, quality=0.3)
        state = call_reranker_v2.breaker.state.value
        print(f"  Call {i+1}: result={r!r:.40s}, state={state}")


# ---------------------------------------------------------------------------
# Demo 3: any_of composition
# ---------------------------------------------------------------------------

def demo_any_of():
    _registry.clear()
    print("\n=== Demo 3: any_of(latency_above, quality_below) ===")

    @circuit_breaker(
        trip_on=any_of(
            latency_above(threshold_ms=500, window=3),
            quality_below(threshold=0.6, window=3),
        ),
        fallback=lambda q, c, **kw: {
            "ranked": c,
            "confidence": 0.1,
            "source": "cheap_fallback",
        },
        half_open_after=0.05,
        recovery_threshold=1,
        name="reranker_v3",
    )
    def call_reranker_v3(query, candidates, quality=0.9):
        result = mock_reranker(query, candidates, quality=quality)
        report_quality(result["confidence"])
        return result

    candidates = ["doc_a", "doc_b"]
    # 3 low-quality calls fill the window; quality_below trips on call 3
    for i in range(3):
        r = call_reranker_v3("query", candidates, quality=0.3)
        state = call_reranker_v3.breaker.state.value
        print(f"  Call {i+1}: state={state}, source={r.get('source', 'model')}")


# ---------------------------------------------------------------------------
# Demo 4: Fallback variants (callable, constant, "raise")
# ---------------------------------------------------------------------------

def demo_fallback_variants():
    _registry.clear()
    print("\n=== Demo 4: Fallback variants ===")

    # --- 4a: callable fallback ---
    @circuit_breaker(
        trip_on=consecutive_failures(2),
        fallback=lambda q, c: f"cheap_answer_for_{q}",
        half_open_after=0.05,
        name="reranker_callable_fb",
    )
    def fn_callable_fallback(q, c):
        raise RuntimeError("model down")

    # Call 1: raises (1 failure, not yet tripped)
    try:
        fn_callable_fallback("my_query", [])
    except RuntimeError as exc:
        print(f"  [callable fallback] call 1 raised (expected): {exc}")

    # Call 2: trips (2nd consecutive failure) → callable fallback invoked
    result = fn_callable_fallback("my_query", [])
    print(
        f"  [callable fallback] call 2 tripped → fallback result: {result!r}, "
        f"state={fn_callable_fallback.breaker.state.value}"
    )

    # Call 3: breaker OPEN → callable fallback
    result = fn_callable_fallback("my_query", [])
    print(
        f"  [callable fallback] call 3 (open) → fallback result: {result!r}, "
        f"state={fn_callable_fallback.breaker.state.value}"
    )

    # --- 4b: constant fallback ---
    @circuit_breaker(
        trip_on=consecutive_failures(2),
        fallback={"ranked": [], "source": "constant_fallback"},
        half_open_after=0.05,
        name="reranker_constant_fb",
    )
    def fn_constant_fallback(q, c):
        raise RuntimeError("model down")

    try:
        fn_constant_fallback("q", [])
    except RuntimeError:
        pass  # first failure re-raised
    result = fn_constant_fallback("q", [])
    print(
        f"  [constant fallback] tripped → fallback result: {result!r}, "
        f"state={fn_constant_fallback.breaker.state.value}"
    )

    # --- 4c: "raise" fallback (default) ---
    @circuit_breaker(
        trip_on=consecutive_failures(2),
        fallback="raise",
        half_open_after=0.05,
        name="reranker_raise_fb",
    )
    def fn_raise_fallback(q, c):
        raise RuntimeError("model down")

    try:
        fn_raise_fallback("q", [])
    except RuntimeError:
        pass  # first failure re-raised

    # Second call trips the breaker; since fallback="raise", CircuitBreakerOpen is raised
    try:
        fn_raise_fallback("q", [])
    except CircuitBreakerOpen as exc:
        print(
            f"  [raise fallback] tripped → CircuitBreakerOpen: {exc}, "
            f"state={fn_raise_fallback.breaker.state.value}"
        )

    # Third call: OPEN with raise fallback
    try:
        fn_raise_fallback("q", [])
    except CircuitBreakerOpen as exc:
        print(f"  [raise fallback] open → CircuitBreakerOpen (open state): {exc}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    demo_report_quality()
    demo_score_fn()
    demo_any_of()
    demo_fallback_variants()
    print("\nDone. All examples completed successfully.")


if __name__ == "__main__":
    main()
