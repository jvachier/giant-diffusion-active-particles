"""The plans in simulation/plans are the record of the stored simulations: format, and agreement with the results."""

import csv

import numpy as np
import pytest

from numerical.plan_sims import HEADER, PLANS, RES, plan_curves, plan_tau_scan, tilts

ROOT = RES.parent
AS_RUN = ["D_study_1d", "D001", "tau_scan_1d", "robustness", "blind_test"]


def read_plan(name: str) -> list[dict[str, str]]:
    lines = [x for x in (PLANS / f"{name}.csv").read_text().splitlines() if not x.startswith("#")]
    assert lines[0] == HEADER
    return list(csv.DictReader(lines))


@pytest.mark.data("sims", "../simulation/plans/D001.csv")
@pytest.mark.parametrize("name", AS_RUN)
def test_as_run_plan_matches_stored_tilts(name: str) -> None:
    planned: dict[str, list[str]] = {}
    stored: dict[str, list[str]] = {}
    for r in read_plan(name):
        planned.setdefault(r["out"], []).extend(r["F"].split())
    for out in planned:
        lines = [x for x in (ROOT / out).read_text().splitlines() if not x.startswith("#")]
        stored[out] = [r["Fmag"] for r in csv.DictReader(lines)]
    assert planned == stored


@pytest.mark.data("numerical/tau_scan_1d.npz", "../simulation/plans/tau_scan_1d.csv")
def test_tau_scan_plan_has_the_settings_of_the_stored_runs() -> None:
    lines = plan_tau_scan(np.load(RES / "numerical" / "tau_scan_1d.npz"), "results/sims/tau_scan_1d")
    new = {r["out"]: r for r in csv.DictReader([HEADER, *lines])}
    old = {r["out"]: r for r in read_plan("tau_scan_1d")}
    assert new.keys() == old.keys()
    for out in new:
        assert {k: v for k, v in new[out].items() if k != "F"} == {k: v for k, v in old[out].items() if k != "F"}


@pytest.mark.data("numerical/th_1d_D.npz")
def test_curves_plan_follows_the_rules() -> None:
    z = np.load(RES / "numerical" / "th_1d_D.npz")
    rows = list(csv.DictReader([HEADER, *plan_curves(z, "t.csv", grid=tilts("0.25:3:12"), Tmax=2e4)]))
    assert rows
    for r in rows:
        T = float(r["T"])
        assert T == 2e4 or np.log2(T / 200) % 1 == 0
        assert T >= min(2e4, 200 * float(r["tau"]) * (r["scen"] != "passive"))
        assert all(0.05 <= float(f) <= 3 for f in r["F"].split())
        assert (float(r["va"]) == 0) == (r["scen"] == "passive")
