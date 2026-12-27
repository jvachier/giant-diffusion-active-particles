"""The commands refuse wrong input and never overwrite results."""

import sys
from pathlib import Path

import pytest

from numerical import run_numerical
from respath import unused


def test_existing_results_are_not_overwritten(tmp_path: Path) -> None:
    assert unused(tmp_path / "new.npz") == tmp_path / "new.npz"
    (tmp_path / "old.npz").touch()
    with pytest.raises(SystemExit, match="exists"):
        unused(tmp_path / "old.npz")


@pytest.mark.parametrize("option", [["--scen", "s4"], ["--dirs", "11"], ["--dim", "4"]])
def test_unknown_names_are_refused(option: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_numerical.py", "--dim", "1", "--out", "test_unknown.npz", *option])
    with pytest.raises(SystemExit) as e:
        run_numerical.main()
    assert e.value.code == 2


def test_cache_key_follows_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    task = (1, "1d", "s2", 0.1, 1.0, 0.45)
    key = run_numerical.tkey(task)
    assert key == run_numerical.tkey(task)
    monkeypatch.setattr(run_numerical, "SETTINGS", [{"scenarios": {"s2": 2.0}}])
    assert key != run_numerical.tkey(task)
