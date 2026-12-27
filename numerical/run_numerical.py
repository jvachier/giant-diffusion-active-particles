"""Parallel driver for every analytical curve of the paper (Gaussian wells, F_c = 1), in d = 1, 2, 3.

    uv run numerical/run_numerical.py --dim 1 --scen passive,s1,s2,s3 --D 0.01,0.1,1 --F 0:3:121 --out th_1d.npz
    uv run numerical/run_numerical.py --dim 2 --scen s1,s3 --D 0.1 --F 0:3:61 --out th_2d.npz
    uv run numerical/run_numerical.py --dim 1 --scen s2 --D 0.01:1:9 --peak --out peak_1d.npz     (max over F, and F*)

Scenarios (tau_a from config/model.toml, v_a = 0.45 unless --va):
  passive : v_a = 0, thermal D.                         1D: Reimann integrals. nD: passive cell problem.
  s1      : tau_a = 0.05. Passive problem with D + D_a.  1D: Reimann.           nD: passive cell problem.
  s2      : tau_a = 1. Full cell problem in (r, eta).   1D: Fourier x Hermite (cell1d). nD: cellactive (2D sparse LU,
            3D GMRES).
  s3      : tau_a = 100. E_eta[D_p] + tau_a S.          1D: Hermite form on cached passive tables. nD: Gauss-Hermite
            average of passive cell problems.
Directions (nD): 2D 10, 11; 3D 100, 111 (--dirs to restrict). D_par = n.D.n and D_perp = (tr D - D_par)/(d-1).

Resolution is chosen per point from the convergence tests in numerical/README.md (grid()); a point that has no converged
grid in reasonable time (3D below D = 0.1) is refused with a message instead of returning a wrong number.

Parallel: one task per (direction, scenario, D, F), process pool with 1 BLAS thread per worker; heavy tasks (3D s2 and
s3) use at most 2 workers. Every finished task is written to results/numerical/cache/, so an interrupted run resumes where
it stopped. Output: results/numerical/<out> with, for each curve, keys "<dir>_<scen>_D<D>_v" (F x d) and "..._D" (F x d x d);
with --peak, "<dir>_<scen>_peak" and "<dir>_<scen>_Fstar" over the D list.
"""

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_v] = "1"
import argparse
import hashlib
import json
import time
from collections.abc import Iterable
from concurrent.futures import Executor
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from respath import RES, unused
from settings import DIRS, MODEL, NUMERICAL, TAU, UNIT, VA, Array, active_diffusion
from settings import D as D_MODEL

RUN = NUMERICAL["run"]
CACHE = RES / "numerical" / "cache"
_cells: dict[tuple[Any, ...], Any] = {}  # solvers with their matrices, one per grid and worker
Task = tuple[int, str, str, float, float, float]  # d, direction, scenario, D, F, v_a
# Settings that change a result and are not in the task: part of the cache key, so that a changed config is recomputed.
SETTINGS = [MODEL, *(NUMERICAL[k] for k in ("reimann", "passive_table", "scenario3_1d"))]
Point = tuple[Array, Array]  # v[d], D[d, d]


def grid(d: int, scen: str, D: float, F: float) -> dict[str, int]:
    """Resolution for a point, from config/numerical.toml.

    --grid n=..,N=.. overrides the choice (exploratory runs).

    Raises:
        ValueError: No converged grid exists at affordable cost.
    """
    if os.environ.get("RT_GRID"):  # set by --grid; environment so that the spawned workers see it too
        return {k: int(v) for k, v in (x.split("=") for x in os.environ["RT_GRID"].split(","))}
    if d == 1:
        return dict(NUMERICAL["general_1d"])
    grids = NUMERICAL[f"grid_{d}d"]
    Dt = D + (active_diffusion(TAU["s1"]) if scen == "s1" else 0.0)
    if Dt < grids.get("D_min", 0.0):
        raise ValueError(f"{d}D at D = {D:g}: no converged grid at affordable cost")
    rule = grids["passive" if scen == "s1" else scen]
    g = {k: v for k, v in rule.items() if k not in ("small_D", "low_F")}
    if "small_D" in rule and Dt < rule["small_D"]["below"]:
        g.update({k: v for k, v in rule["small_D"].items() if k != "below"})
    if "low_F" in rule and F <= rule["low_F"]["up_to"]:
        g.update({k: v for k, v in rule["low_F"].items() if k != "up_to"})
    return g


def cell(kind: str, d: int, n: int, N: int = 0) -> Any:
    """The solver object of a grid, built once per worker. kind: "passive" or "active" (N: Hermite degree)."""
    key = (kind, d, n, N)
    if key not in _cells:
        if kind == "passive":
            from numerical.solvers.celld import Cell

            _cells[key] = Cell(d, n)
        elif d == 2:
            from numerical.solvers.cellactive import ActiveCell

            _cells[key] = ActiveCell(d, n, N)
        else:
            from numerical.solvers.cellactive import ActiveCellIter

            _cells[key] = ActiveCellIter(d, n, N)
    return _cells[key]


def point(task: Task) -> Point:
    """One analytical point. task = (d, dir, scen, D, F, va). Returns (v[d], D[d, d])."""
    d, dk, scen, D, F, va = task
    s = va / np.sqrt(2)
    tau = TAU.get(scen, 0.0)  # 0: passive
    Da = active_diffusion(tau, va)
    u = UNIT[dk]
    g = grid(d, scen, D, F)
    if d == 1:
        if scen in ("passive", "s1"):
            from numerical.solvers.analytic_1d import FAST, v_deff

            v, De = v_deff(F, D + (Da if scen == "s1" else 0), "gauss", **FAST)
            return np.array([v]), np.array([[De]])
        if scen == "s2":
            from numerical.solvers.cell1d import solve

            v, De, _ = solve("gauss", F, D, s, tau, g["K"], g["N"])
            return np.array([v]), np.array([[De]])
        from numerical.solvers.scenario3_1d import Passive, scen3_hermite

        P = _cells.setdefault(("P1", D), Passive("gauss", D))
        v, De, _, _ = scen3_hermite(P, F, s, tau)
        return np.array([v]), np.array([[De]])
    if scen in ("passive", "s1"):
        return cell("passive", d, g["n"]).solve(F * u, D + (Da if scen == "s1" else 0))
    if scen == "s3":
        from numerical.solvers.celld import scenario3_nd

        vd, Dp, S = scenario3_nd(cell("passive", d, g["n"]), F * u, D, s, g["nodes"])
        return vd, Dp + tau * S
    return cell("active", d, g["n"], g["N"]).solve(F * u, D, s, tau)


def tkey(task: Task) -> str:
    """Name of the cache file of a task: a hash of its parameters and its grid."""
    return hashlib.md5(
        json.dumps(
            [
                task[0],
                task[1],
                task[2],
                round(task[3], 6),
                round(task[4], 6),
                task[5],
                grid(task[0], task[2], task[3], task[4]),
                SETTINGS,
            ]
        ).encode()
    ).hexdigest()


def cached_point(task: Task) -> Point:
    """point(task), read from the cache or computed and stored there."""
    f = CACHE / (tkey(task) + ".npz")
    if f.exists():
        z = np.load(f)
        return z["v"], z["D"]
    v, Dm = point(task)
    np.savez(f, v=v, D=Dm, task=json.dumps(list(task)))
    return v, Dm


def passive_tables(Ds: Iterable[float], ex: Executor) -> None:
    """1D scenario 3 needs the passive v_p, D_p on a fine tilt grid (scenario3_1d.table); build missing ones in the pool."""
    from numerical.solvers.scenario3_1d import table_file, table_tilts

    for D in Ds:
        fn = table_file("gauss", D)
        if fn.exists():
            continue
        Fg = table_tilts()
        vd = np.vstack(list(ex.map(_vd_chunk, [(D, c) for c in np.array_split(Fg, 48)])))
        np.savez(fn, F=Fg, v=vd[:, 0], d=vd[:, 1])
        print(f"passive table D={D:g} built", flush=True)


def _vd_chunk(a: tuple[float, Array]) -> Array:
    """Passive v and D for a chunk (D, tilts) of the table."""
    from numerical.solvers.analytic_1d import TABLE, v_deff

    D, Fs = a
    return np.array([v_deff(F, D, "gauss", **TABLE) for F in Fs])


def heavy(task: Task) -> bool:
    """3D s2/s3 and the fine 2D s2 grid (~4 GB per worker) run with at most heavy_workers workers."""
    if task[0] == 3 and task[2] in ("s2", "s3"):
        return True
    return (
        task[0] == 2 and task[2] == "s2" and grid(task[0], task[2], task[3], task[4]).get("n", 0) >= RUN["heavy_n_2d"]
    )


def run(tasks: list[Task], workers: int, label: str) -> dict[Task, Point]:
    """Evaluate tasks in parallel (cached); heavy ones with fewer workers. Prints an estimate after the first batch."""
    out: dict[Task, Point] = {}
    t0 = time.time()
    for group, nw in (
        ([t for t in tasks if not heavy(t)], workers),
        ([t for t in tasks if heavy(t)], min(RUN["heavy_workers"], workers)),
    ):
        todo = [t for t in group if not (CACHE / (tkey(t) + ".npz")).exists()]
        COST = {"s2": 0, "s3": 1, "s1": 2, "passive": 2}  # slowest first: honest estimate, no long tail
        todo.sort(key=lambda t: (COST[t[2]], t[3]))
        for t in group:
            if t not in todo:
                out[t] = cached_point(t)
        if not todo:
            continue
        print(f"{label}: {len(todo)} points to compute ({len(group) - len(todo)} cached), {nw} workers", flush=True)
        with ProcessPoolExecutor(nw) as ex:
            if any(t[0] == 1 and t[2] == "s3" for t in todo):
                passive_tables(sorted({t[3] for t in todo if t[0] == 1 and t[2] == "s3"}), ex)
            t1 = time.time()
            for j, (t, r) in enumerate(zip(todo, ex.map(cached_point, todo, chunksize=1))):
                out[t] = r
                if j + 1 == 2 * nw:
                    print(
                        f"  first {j + 1} points: {time.time() - t1:.0f} s -> about "
                        f"{(time.time() - t1) / (j + 1) * len(todo) / 60:.1f} min for this group",
                        flush=True,
                    )
                if (j + 1) % max(1, len(todo) // 10) == 0:
                    print(f"  {j + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    return out


def flist(s: str) -> Array:
    """Tilts from a:b:n (n points from a to b) or a comma-separated list."""
    if ":" in s:
        a, b, n = s.split(":")
        return np.round(np.linspace(float(a), float(b), int(n)), 6)
    return np.array([float(x) for x in s.split(",")])


def logD(s: str) -> Array:
    """As flist, with logarithmic spacing for a:b:n."""
    if ":" in s:
        a, b, n = s.split(":")
        return np.round(np.logspace(np.log10(float(a)), np.log10(float(b)), int(n)), 5)
    return flist(s)


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, required=True, choices=sorted(DIRS))
    ap.add_argument("--scen", default="passive,s1,s2,s3")
    ap.add_argument("--dirs", default=None)
    ap.add_argument("--D", default=f"{D_MODEL:g}", help="list a,b,c or log range a:b:n")
    ap.add_argument("--F", default=RUN["F"], help="list or linear range a:b:n")
    ap.add_argument("--va", type=float, default=VA)
    ap.add_argument("--peak", action="store_true", help="max over F per D: coarse scan on --F, then bounded refinement")
    ap.add_argument("--workers", type=int, default=RUN["workers"])
    ap.add_argument("--grid", default=None, help="override the resolution, e.g. n=17,N=8 (exploratory)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.grid:
        os.environ["RT_GRID"] = a.grid
    fn = unused(RES / "numerical" / a.out)
    d = a.dim
    dirs = a.dirs.split(",") if a.dirs else list(DIRS[d])
    scens = a.scen.split(",")
    if unknown := (set(dirs) - set(DIRS[d])) | (set(scens) - {"passive", *TAU}):
        ap.error(f"unknown in {d}D: {', '.join(sorted(unknown))}")
    Ds, Fs = logD(a.D), flist(a.F)
    jobs = []
    for dk in dirs:
        for sc in scens:
            for D in Ds:
                try:
                    grid(d, sc, D, 1.0)
                    jobs.append((dk, sc, float(D)))
                except ValueError as e:
                    print("skipped:", e)
    if not jobs:
        raise SystemExit("nothing to compute")
    tasks = [(d, dk, sc, D, float(F), a.va if sc != "passive" else 0.0) for dk, sc, D in jobs for F in Fs]
    CACHE.mkdir(parents=True, exist_ok=True)
    res = run(tasks, a.workers, f"{d}D")
    o = {"F": Fs, "D": Ds, "va": a.va}
    for dk, sc, D in jobs:
        V = np.array([res[(d, dk, sc, D, float(F), a.va if sc != "passive" else 0.0)][0] for F in Fs])
        M = np.array([res[(d, dk, sc, D, float(F), a.va if sc != "passive" else 0.0)][1] for F in Fs])
        o[f"{dk}_{sc}_D{D:g}_v"], o[f"{dk}_{sc}_D{D:g}_D"] = V, M
    if a.peak:
        refine = []
        for dk, sc, D in jobs:
            u = UNIT[dk]
            y = np.array([u @ M @ u for M in o[f"{dk}_{sc}_D{D:g}_D"]])
            i = int(np.argmax(y))
            refine.append((dk, sc, D, Fs[max(i - 1, 0)], Fs[min(i + 1, len(Fs) - 1)], y[i], Fs[i]))
        with ProcessPoolExecutor(a.workers) as ex:
            rr = list(ex.map(_refine, [(d, r[0], r[1], r[2], r[3], r[4], a.va) for r in refine]))
        for (dk, sc, D, lo, hi, y0, F0), (Fx, yx) in zip(refine, rr):
            o.setdefault(f"{dk}_{sc}_peak", []).append(max(yx, y0))
            o.setdefault(f"{dk}_{sc}_Fstar", []).append(Fx if yx >= y0 else F0)
    np.savez(fn, **o)
    print("saved", fn)


def _refine(a: tuple[int, str, str, float, float, float, float]) -> tuple[float, float]:
    """Position and value of the maximum of D_par between two tilts. a = (d, direction, scenario, D, lo, hi, v_a)."""
    from scipy.optimize import minimize_scalar

    d, dk, sc, D, lo, hi, va = a
    u = UNIT[dk]
    f = lambda F: -(u @ cached_point((d, dk, sc, D, float(F), va if sc != "passive" else 0.0))[1] @ u)
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": RUN["peak_F_tolerance"]})
    return r.x, -r.fun


if __name__ == "__main__":
    main()
