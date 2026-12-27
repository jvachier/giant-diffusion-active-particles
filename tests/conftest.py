"""The data (.npz, .csv) is not in git: tests marked with the files they need are skipped where these are missing."""

import pytest

from respath import RES


def pytest_configure(config: pytest.Config) -> None:
    """Registers the marker."""
    config.addinivalue_line("markers", "data(*paths): files, relative to results/, that the test needs")


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skips a test whose data is missing."""
    for mark in item.iter_markers("data"):
        missing = [p for p in mark.args if not (RES / p).exists()]
        if missing:
            pytest.skip(f"no data: {', '.join(missing)}")
