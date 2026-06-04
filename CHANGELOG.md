# Changelog

All notable changes to ml-breaker are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-06-04
### Fixed
- Added input validation: ValueError on invalid half_open_after or
  recovery_threshold values
- CircuitBreakerOpen now has a human-readable __str__ representation
- Added py.typed PEP 561 marker for mypy compatibility
- Added smoke test for examples/reranker_example.py in CI

## [0.1.0] - 2026-06-04
### Added
- CircuitBreaker state machine: CLOSED, OPEN, HALF_OPEN
- @circuit_breaker decorator with trip_on, fallback, half_open_after,
  recovery_threshold, name, require_quality_signal, on_state_change
- Built-in conditions: quality_below, latency_above, error_rate_above,
  consecutive_failures
- Compositors: any_of, all_of
- report_quality() side-channel via contextvars
- score_fn shortcut on quality_below
- Global registry with CircuitBreaker.get() and CircuitBreaker.all()
- Optional Prometheus metrics hook (ml_breaker.metrics.PrometheusMetrics)
- Thread-safe via threading.RLock
- Zero mandatory dependencies
- Full test suite: 52 tests, 87% coverage
- GitHub Actions CI matrix: Python 3.9, 3.10, 3.11, 3.12
