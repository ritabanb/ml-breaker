from contextvars import ContextVar
from typing import Optional

_quality_var: ContextVar[Optional[float]] = ContextVar("_quality_var", default=None)


def report_quality(score: float) -> None:
    """Write quality score to context variable for the current async/thread context.

    Raises TypeError if score is not a real number (int or float).
    Booleans are rejected even though bool is a subclass of int.
    """
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        raise TypeError(
            f"quality score must be a real number (int or float), not {type(score).__name__}"
        )
    _quality_var.set(score)


def _consume_quality() -> Optional[float]:
    """Read and reset the quality variable for the current context.

    Returns the stored quality score, or None if nothing was stored.
    Resets the variable to None after reading.
    Never raises.
    """
    try:
        value = _quality_var.get()
        _quality_var.set(None)
        return value
    except Exception:  # pragma: no cover
        return None
