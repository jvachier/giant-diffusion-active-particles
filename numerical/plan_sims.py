"""Write a simulation plan from the numerical results.

The plan is a CSV that the native program run_sims executes
(simulation/plans/README.md); this script starts no simulation.

    uv run numerical/plan_sims.py curves th_1d_D.npz --Fgrid 0.25:3:12 --table sims_1d.csv --out my_plan.csv
    uv run numerical/plan_sims.py tau-scan --out my_tau_scan.csv
    simulation/build/run_sims simulation/plans/my_plan.csv --dry      # then without --dry

curves: for each curve (direction, scenario, D) of a file written by run_numerical.py, simulate only where it matters
and only as long as needed (values in config/simulation.toml):
  - tilts: the peak F*, F* -+ the half width at half maximum and -+ half of it, one point well above and one below F_c
    (F_extra, or --Fgrid), but only where the numerical D_par exceeds --Dmin: below that a particle does not leave its
    well in any affordable run, and the simulation would only show "trapped";
  - run length: T = max(T_min, T_over_tau tau_a, T_over_tc t_c), with t_c = D_par / (v max(F - v, 0.1 F)) the correlation
    time of the trapped/running alternation (two-state estimate), rounded up to T_min x 2^k and capped at --Tmax.
tau-scan: tilts around the numerical peak for each tau_a of Fig. 6, at T/4, T/2 and T, dt = min(dt, tau_a / 20).
"""

import argparse
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
from respath import RES
from settings import SIMULATION, TAU, UNIT, VA, Array, D

HEADER = "mode,out,dir,scen,tau,D,va,V0,F,T,dt,ntraj,seed"
PLANS = ROOT / "simulation" / "plans"
RUN, CURVES, SCAN = SIMULATION["run"], SIMULATION["plan_curves"], SIMULATION["plan_tau_scan"]
TAU = {"passive": 1.0, **TAU}  # passive: v_a = 0, tau_a only has to be positive


def line(
    mode: str,
    out: str,
    dk: str,
    scen: str,
    tau: float,
    D: float,
    va: float,
    F: Iterable[float],
    T: float,
    dt: float,
    ntraj: int,
    seed: int,
) -> str:
    """One plan line: one GPU launch, all tilts F at the same run length."""
    tilts = " ".join(f"{x:.6g}" for x in F)
    numbers = [f"{x:.6g}" for x in (tau, D, va, 1.0)]
    return ",".join([mode, out, dk, scen, *numbers, tilts, f"{T:.6g}", f"{dt:.6g}", str(ntraj), str(seed)])


def pick(
    F: Array, y: Array, v: Array, scen: str, Dmin: float, Tmax: float, grid: Array | None = None
) -> list[tuple[float, float]]:
    """Tilts and run lengths [(F, T)] for one curve with D_par = y and drift v (rules in the module docstring)."""
    i = int(np.argmax(y))
    peak = F[i]
    above = F[y >= y[i] / 2]
    w = max(CURVES["min_half_width"], (above.max() - above.min()) / 2)
    wanted = [peak - w, peak + w, peak - w / 2, peak + w / 2, *CURVES["F_extra"]] if grid is None else list(grid)
    points: list[tuple[float, float]] = []
    T_min = CURVES["T_min"]
    for f in [peak, *wanted]:
        f = float(np.clip(np.round(f, 3), CURVES["F_min"], CURVES["F_max"]))
        if any(abs(f - x) < CURVES["min_spacing"] for x, _ in points):
            continue
        yf, vf = np.interp(f, F, y), np.interp(f, F, v)
        if yf < Dmin:
            continue
        tc = yf / max(vf * max(f - vf, 0.1 * f), 1e-6)  # floor: above F_c the particle slides, v -> F
        T = max(T_min, CURVES["T_over_tau"] * TAU[scen], CURVES["T_over_tc"] * tc)
        points.append((f, min(Tmax, T_min * 2 ** np.ceil(np.log2(T / T_min)))))  # powers of two: points share launches
    return points


def plan_curves(
    z: Mapping[str, Array],
    table: str,
    only: str | None = None,
    grid: Array | None = None,
    va: float = VA,
    Dmin: float = CURVES["D_min"],
    Tmax: float = SIMULATION["rerun"]["T_max"],
    ntraj: int = RUN["ntraj"],
    seed: int = RUN["seed"],
) -> list[str]:
    """Plan lines for the curves of a run_numerical.py file z, all appended to one table."""
    groups: dict[tuple[str, str, float, float], list[float]] = {}
    for key in z:
        if key == "D" or not key.endswith("_D") or (only and only not in key):
            continue
        dk, scen, tag = key[:-2].split("_")
        u = UNIT[dk]
        y = np.array([u @ M @ u for M in z[key]])
        for f, T in pick(z["F"], y, z[key[:-2] + "_v"] @ u, scen, Dmin, Tmax, grid):
            groups.setdefault((dk, scen, float(tag[1:]), T), []).append(f)
    return [
        line("table", table, dk, scen, TAU[scen], D, 0 if scen == "passive" else va, F, T, RUN["dt"], ntraj, seed)
        for (dk, scen, D, T), F in sorted(groups.items())
    ]


def plan_tau_scan(z: Mapping[str, Array], folder: str) -> list[str]:
    """Plan lines of the 1D tau_a scan around the numerical peak positions of tau_scan_1d.npz."""
    lines = []
    for i, tau in enumerate(SCAN["tau"]):
        peak = np.interp(np.log(tau), np.log(z["tau"]), z["gen_Fstar"])
        width = next(w for tau_max, w in SCAN["half_width"] if tau <= tau_max)
        F = np.round(peak + width * np.linspace(-1, 1, SCAN["tilts"]), 4)
        T = max(SCAN["T_min"], SCAN["T_over_tau"] * tau)
        dt = min(RUN["dt"], tau / SCAN["tau_over_dt"])
        for j, Tj in enumerate(T * x for x in SCAN["T_fractions"]):
            out = f"{folder}/sim_tau{tau:g}_T{Tj:g}.csv"
            seed = SCAN["seed"] + 10 * i + j
            lines.append(line("file", out, "1d", "-", tau, D, VA, F, Tj, dt, RUN["ntraj"], seed))
    return lines


def tilts(s: str) -> Array:
    """a:b:n (inclusive range) or a comma-separated list."""
    if ":" in s:
        a, b, n = s.split(":")
        return np.linspace(float(a), float(b), int(n))
    return np.array([float(x) for x in s.split(",")])


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("curves", help="points and run lengths from curves of run_numerical.py")
    c.add_argument("npz", help="file in results/numerical/")
    c.add_argument("--table", required=True, help="output table in results/sims/D_study/ (one per dimension)")
    c.add_argument("--only", help="restrict to curves whose key contains this text, e.g. s1_D0.01")
    c.add_argument("--Fgrid", type=tilts, help="use these tilts (a:b:n or list) besides the peak")
    c.add_argument("--va", type=float, default=VA)
    c.add_argument("--Dmin", type=float, default=CURVES["D_min"])
    c.add_argument("--Tmax", type=float, default=SIMULATION["rerun"]["T_max"])
    c.add_argument("--ntraj", type=int, default=RUN["ntraj"])
    c.add_argument("--seed", type=int, default=RUN["seed"])
    t = sub.add_parser("tau-scan", help="the 1D tau_a scan of Fig. 6")
    t.add_argument("--folder", default="results/sims/tau_scan_1d")
    for p in (c, t):
        p.add_argument("--out", required=True, help="plan file name, written to simulation/plans/")
    a = ap.parse_args()
    if a.kind == "curves":
        z = np.load(RES / "numerical" / a.npz)
        table = f"results/sims/D_study/{a.table}"
        lines = plan_curves(z, table, a.only, a.Fgrid, a.va, a.Dmin, a.Tmax, a.ntraj, a.seed)
    else:
        lines = plan_tau_scan(np.load(RES / "numerical" / "tau_scan_1d.npz"), a.folder)
    out = PLANS / a.out
    if out.exists():
        sys.exit(f"{out} exists: plans record what was run; choose another name")
    out.write_text("\n".join([f"# {' '.join(sys.argv[1:])}", HEADER, *lines]) + "\n")
    print(f"{len(lines)} launches -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
