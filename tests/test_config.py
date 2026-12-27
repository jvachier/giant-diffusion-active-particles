"""config/*.toml: consistent with the stored results of the paper, and readable by the C++ reader."""

import csv
import re

import numpy as np
import pytest

from numerical.run_numerical import grid
from numerical.solvers import analytic_1d, cell1d, celld
from respath import rp
from settings import CONFIG, CRITICAL_TILT, SIMULATION, TAU, VA, D, L

FC_TOLERANCE = 1e-6


def stored(name: str) -> tuple[str, list[dict[str, str]]]:
    lines = rp(name).read_text().splitlines()
    return lines[0], list(csv.DictReader(x for x in lines if not x.startswith("#")))


@pytest.mark.data("sims/D0.1/scen_1d_gauss.csv")
def test_model_is_the_one_of_the_stored_simulations() -> None:
    _, rows = stored("scen_1d_gauss.csv")
    assert {float(r["tau"]) for r in rows} == set(TAU.values())
    assert {float(r["D"]) for r in rows} == {D}
    assert {float(r["va"]) for r in rows} == {VA}


@pytest.mark.data("sims/D_study/sims_1d.csv")
def test_run_settings_are_those_of_the_stored_simulations() -> None:
    header, _ = stored("D_study/sims_1d.csv")
    meta = dict(x.split("=") for x in header.split() if "=" in x)
    run = SIMULATION["run"]
    assert float(meta["dt"]) == run["dt"]
    assert int(meta["ntraj"]) == run["ntraj"]
    assert int(meta["seed"]) == run["seed"]
    assert float(meta["t1"]) == run["discard_fraction"] * float(meta["T"])


def test_wells_have_the_configured_critical_tilt() -> None:
    x = np.linspace(-L / 2, L / 2, 20001)
    slope = np.abs(analytic_1d.A_GAUSS * analytic_1d.gp(x)).max()
    assert slope == pytest.approx(CRITICAL_TILT, abs=FC_TOLERANCE)
    assert analytic_1d.A_GAUSS == pytest.approx(celld.A_GAUSS) == pytest.approx(cell1d._AG)


@pytest.mark.parametrize(
    "d, scen, D, F, expected",
    [
        (1, "s2", 0.01, 1.0, {"K": 32, "N": 30}),
        (2, "passive", 0.1, 1.0, {"n": 33}),
        (2, "s1", 0.045, 1.0, {"n": 33}),  # D + D_a = 0.05006
        (2, "s1", 0.01, 1.0, {"n": 49}),
        (2, "s2", 0.1, 1.0, {"n": 17, "N": 8}),
        (2, "s2", 0.01, 1.0, {"n": 25, "N": 10}),
        (2, "s3", 0.1, 1.0, {"n": 33, "nodes": 12}),
        (2, "s3", 0.01, 1.0, {"n": 49, "nodes": 12}),
        (3, "s1", 0.1, 1.0, {"n": 15}),
        (3, "s2", 0.1, 0.5, {"n": 19, "N": 4}),
        (3, "s2", 0.1, 0.6, {"n": 15, "N": 4}),
        (3, "s3", 0.1, 1.0, {"n": 13, "nodes": 8}),
    ],
)
def test_converged_grids(d: int, scen: str, D: float, F: float, expected: dict[str, int]) -> None:
    g = grid(d, scen, D, F)
    assert list(g.items()) == list(expected.items())  # the order enters the cache keys


@pytest.mark.parametrize("scen", ["passive", "s1", "s2", "s3"])
def test_3d_at_small_D_is_refused(scen: str) -> None:
    with pytest.raises(ValueError, match="no converged grid"):
        grid(3, scen, 0.01, 1.0)


@pytest.mark.parametrize("name", ["model", "simulation", "launch_example"])
def test_native_reader_can_parse(name: str) -> None:
    """simulation/config.h reads [section] and key = value, each on one line."""
    for line in (CONFIG / f"{name}.toml").read_text().splitlines():
        line = line.split("#")[0].strip()
        assert not line or re.fullmatch(r"\[\w+\]|\w+ = \S.*[^,\[]", line) or re.fullmatch(r"\w+ = \S", line), line
