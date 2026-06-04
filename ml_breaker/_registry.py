"""Global registry for CircuitBreaker instances."""

import logging
from typing import Any

# Module-level registry
_registry: dict = {}


def register(name: str, breaker: Any) -> None:
    """Register a breaker.

    - If name not in registry: add it.
    - If name already exists with the SAME instance: no-op (allows re-decoration).
    - If name already exists with a DIFFERENT instance: raise ValueError.

    Args:
        name: The name to register the breaker under.
        breaker: The circuit breaker instance.

    Raises:
        ValueError: If a different breaker is already registered under this name.
    """
    if name in _registry:
        if _registry[name] is not breaker:
            raise ValueError(
                f"A circuit breaker named '{name}' already exists. "
                f"Use the same name= to share state."
            )
        # Same instance, no-op
        return  # pragma: no cover

    _registry[name] = breaker


def get(name: str) -> Any:
    """Return the breaker for the given name.

    Args:
        name: The name of the breaker to retrieve.

    Returns:
        The registered circuit breaker instance.

    Raises:
        KeyError: If no breaker is registered under this name.
    """
    if name not in _registry:
        raise KeyError(
            f"No circuit breaker named '{name}'. Available: {list(_registry.keys())}"
        )
    return _registry[name]


def all() -> dict:
    """Return a shallow copy of the registry.

    Returns:
        A shallow copy of the registry dictionary.
    """
    return _registry.copy()


def clear() -> None:
    """Empty the registry. For tests only — logs a warning."""
    logging.getLogger(__name__).warning(
        "Registry cleared — this should only happen in tests."
    )
    _registry.clear()
