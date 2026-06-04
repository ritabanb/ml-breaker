"""Optional Prometheus integration for ml-breaker.

Usage::

    from ml_breaker._metrics import PrometheusMetrics
    PrometheusMetrics.register()

Requires the ``prometheus_client`` package, installable via::

    pip install ml-breaker[metrics]
"""

from ml_breaker._breaker import CircuitBreaker

# Module-level metric objects — populated on first register() call.
_state_gauge = None
_trip_counter = None
_call_counter = None
_quality_hist = None
_latency_hist = None

# Guard against double-registration.
_registered: bool = False


class PrometheusMetrics:
    """Attaches Prometheus metrics to all circuit breakers."""

    @classmethod
    def register(cls) -> None:
        """Create Prometheus metrics and attach them to every breaker.

        Raises:
            ImportError: If ``prometheus_client`` is not installed.
        """
        global _state_gauge, _trip_counter, _call_counter
        global _quality_hist, _latency_hist, _registered

        try:
            import prometheus_client  # noqa: F401 — just checking availability
            from prometheus_client import Counter, Gauge, Histogram
        except ImportError:
            raise ImportError(
                "prometheus_client is required for metrics. "
                "Install it with: pip install ml-breaker[metrics]"
            )

        if not _registered:
            _state_gauge = Gauge(
                "ml_breaker_state",
                "Circuit breaker state (0=closed,1=open,2=half_open)",
                ["name"],
            )
            _trip_counter = Counter(
                "ml_breaker_trip_total",
                "Total number of trips",
                ["name"],
            )
            _call_counter = Counter(
                "ml_breaker_call_total",
                "Total calls",
                ["name", "outcome"],
            )
            _quality_hist = Histogram(
                "ml_breaker_quality_score",
                "Quality scores observed",
                ["name"],
            )
            _latency_hist = Histogram(
                "ml_breaker_latency_ms",
                "Call latency in milliseconds",
                ["name"],
            )
            _registered = True

        def hook(event_type, name, *args):
            if event_type == "state_change":
                # args: (new_state,)
                new_state = args[0]
                state_map = {"closed": 0, "open": 1, "half_open": 2}
                _state_gauge.labels(name=name).set(state_map[new_state.value])
                if new_state.value == "open":
                    _trip_counter.labels(name=name).inc()
            elif event_type == "call":
                # args: (outcome, quality, latency_ms)
                outcome, quality, latency_ms = args
                _call_counter.labels(name=name, outcome=outcome).inc()
                if quality is not None:
                    _quality_hist.labels(name=name).observe(quality)
                _latency_hist.labels(name=name).observe(latency_ms)

        # Attach hook to all existing breakers.
        for breaker in CircuitBreaker.all().values():
            breaker._metrics_hook = hook

        # Monkey-patch the registry so future breakers also get the hook.
        import ml_breaker._registry as _reg

        _orig_register = _reg.register

        def _patched_register(name, breaker):
            _orig_register(name, breaker)
            breaker._metrics_hook = hook

        _reg.register = _patched_register
