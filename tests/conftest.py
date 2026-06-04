import pytest
import ml_breaker._registry as _registry


@pytest.fixture(autouse=True)
def clear_registry():
    _registry.clear()
    yield
    _registry.clear()
