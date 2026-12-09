"""Shared pytest configuration.

Tests marked ``@pytest.mark.torch`` need PyTorch and are skipped when it is not installed,
so the core suite runs on any CPU-only machine. A test module that imports torch at the
top level should call ``pytest.importorskip("torch")`` before that import instead.
"""

import importlib.util

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAS_TORCH:
        return
    skip_torch = pytest.mark.skip(reason="torch is not installed")
    for item in items:
        if item.get_closest_marker("torch") is not None:
            item.add_marker(skip_torch)
