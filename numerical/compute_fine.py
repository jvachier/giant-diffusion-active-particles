"""The D = 0.1 curves of Figs. 3-5 on fine tilt grids (Gaussian wells, v_a = 0.45).

Writes results/numerical/fine_*.npz. Grids and steps: [compute_fine] in config/numerical.toml; the values below are those of the paper.

    uv run numerical/compute_fine.py 1d             fine_1d.npz    (F step 0.025): s1, s2 (general expression), s3, and
                                                    the general expression at the three tau_a (ex_*)
    uv run numerical/compute_fine.py 2d             fine_2d.npz    (F step 0.025): s1 (n=25), s3 (n=25, 12^2 nodes)
    uv run numerical/compute_fine.py 3d_s1          fine_3d_s1.npz (F step 0.05):  s1 (n=17)
    uv run numerical/compute_fine.py 3d_s3 KEY      fine_3d_s3_KEY.npz (grid F3D): s3 (n=13, 8^3 nodes)
    uv run numerical/compute_fine.py s2 KEY n N     fine_s2_KEY.npz (F step 0.05 in 2D, grid F3D in 3D): scenario 2
    uv run numerical/compute_fine.py s2_lowF WORKERS [THREADS]
                                                    replaces the points 0 < F <= 0.5 of fine_s2_3d_*.npz by n = 19

KEY: 2d_10, 2d_11, 3d_100, 3d_111. F3D: step 0.1 up to 1.3 (fine around F_c = 1), then 1.5, 1.7, 2.0, 2.5, 3.0.
3D runs resume: F values already in the output file are kept and skipped.
s2_lowF: at F = 0.25 the n = 15 result is off by ~6% (n = 13/15/17/19/21: D_par = 0.0276/0.0232/0.0246/0.02446/0.02447);
from F = 0.5 on n = 15 is converged.
"""

import os
import sys

if sys.argv[1:2] == ["s2_lowF"]:  # several workers: limit the BLAS threads of each before numpy is loaded
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = sys.argv[3] if len(sys.argv) > 3 else "1"
import time
from collections.abc import Callable, Sequence
from multiprocessing import Pool
from typing import Any

import numpy as np

from numerical.solvers.analytic_1d import FINE, v_deff
from numerical.solvers.cell1d import solve
from numerical.solvers.cellactive import ActiveCellIter
from numerical.solvers.celld import Cell, scenario3_nd
from numerical.solvers.scenario3_1d import Passive, scen3_hermite
from respath import out, rp, unused
from settings import NUMERICAL, TAU, Array, D, S, active_diffusion
from settings import UNIT as UNITS

FINE_CURVES, GENERAL = NUMERICAL["compute_fine"], NUMERICAL["general_1d"]
D1 = D + active_diffusion(TAU["s1"])  # scenario 1: D + D_a
UNIT = {f"{len(u)}d_{k}": u for k, u in UNITS.items() if len(u) > 1}
F3D = np.array(FINE_CURVES["F_3d"])
LOW = FINE_CURVES["low_F_3d_s2"]
T0 = time.time()


def tilts(step: float) -> Array:
    """Tilts from 0 to F_max in equal steps."""
    return np.round(np.arange(0, FINE_CURVES["F_max"] + step / 2, step), 4)


def progress(*a: object) -> None:
    """Prints its arguments and the elapsed time."""
    print(*a, round(time.time() - T0), "s", flush=True)


def stack(results: Sequence[tuple[Array, Array]]) -> tuple[Array, Array]:
    """[(v, D), ...] -> arrays v[F, d], D[F, d, d]."""
    return np.array([r[0] for r in results]), np.array([r[1] for r in results])


def scenario3(cell: Cell, F: Array, nodes: int) -> tuple[Array, Array]:
    """Drift and D tensor of scenario 3 from the passive cell problem."""
    v, Dp, Sm = scenario3_nd(cell, F, D, S, nodes)
    return v, Dp + TAU["s3"] * Sm


def curves_1d() -> None:
    """Writes fine_1d.npz."""
    fn = unused(out("fine_1d.npz"))
    Fg = tilts(FINE_CURVES["F_step_1d"])
    o: dict[str, Any] = {"F": Fg, f"s1_{TAU['s1']:g}": np.array([v_deff(F, D1, "gauss", **FINE) for F in Fg])}
    P = Passive("gauss", D)
    s3 = np.array([scen3_hermite(P, F, S, 1.0) for F in Fg])
    o[f"s3_{TAU['s3']:g}"] = np.column_stack([s3[:, 0], s3[:, 2] + TAU["s3"] * s3[:, 3]])
    for scen, tau in TAU.items():
        N = FINE_CURVES["N_long_tau"] if scen == "s3" else GENERAL["N"]
        o[f"ex_{tau:g}"] = np.array([solve("gauss", F, D, S, tau, GENERAL["K"], N)[:2] for F in Fg])
        progress("1d ex", tau)
    o[f"s2_{TAU['s2']:g}"] = o[f"ex_{TAU['s2']:g}"]  # scenario 2 is the general expression
    np.savez(fn, **o)


def curves_2d() -> None:
    """Writes fine_2d.npz."""
    fn = unused(out("fine_2d.npz"))
    grid = FINE_CURVES["grid_2d"]
    Fg, c = tilts(FINE_CURVES["F_step_2d"]), Cell(2, grid["n"])
    o: dict[str, Any] = {"F": Fg}
    for key in ("2d_10", "2d_11"):
        u = UNIT[key]
        o[f"{key}_s1_v"], o[f"{key}_s1_D"] = stack([c.solve(F * u, D1) for F in Fg])
        o[f"{key}_s3_v"], o[f"{key}_s3_D"] = stack([scenario3(c, F * u, grid["nodes"]) for F in Fg])
        progress(key)
    np.savez(fn, **o)


def curves_3d_s1() -> None:
    """Writes fine_3d_s1.npz."""
    fn = unused(out("fine_3d_s1.npz"))
    Fg, c = tilts(FINE_CURVES["F_step_3d_s1"]), Cell(3, FINE_CURVES["grid_3d_s1"]["n"])
    o: dict[str, Any] = {"F": Fg}
    for key in ("3d_100", "3d_111"):
        o[f"{key}_s1_v"], o[f"{key}_s1_D"] = stack([c.solve(F * UNIT[key], D1) for F in Fg])
        progress(key)
    np.savez(fn, **o)


def resumable(
    fname: str, key: str, Fg: Array, point: Callable[[Array], tuple[Array, Array]], resume: bool, **meta: Any
) -> None:
    """Compute point(F vector) for every tilt of Fg, saving after each one; optionally keep the points of fname."""
    done = {}
    if not resume:
        unused(rp(fname))
    elif rp(fname).exists():
        f = np.load(rp(fname))
        done = {float(F): (v, M) for F, v, M in zip(f["F"], f["v"], f["D"]) if np.isclose(Fg, F).any()}
    for F in Fg:
        if done and np.isclose(list(done), F).any():
            continue
        done[float(F)] = point(F * UNIT[key])
        progress(key, F)
        Fs = sorted(done)
        v, M = stack([done[x] for x in Fs])
        np.savez(out(fname), F=np.array(Fs), v=v, D=M, **meta, complete=len(Fs) == len(Fg))


def curves_3d_s3(key: str) -> None:
    """Writes fine_3d_s3_<key>.npz, resumable."""
    grid = FINE_CURVES["grid_3d_s3"]
    c = Cell(3, grid["n"])
    resumable(f"fine_3d_s3_{key}.npz", key, F3D, lambda F: scenario3(c, F, grid["nodes"]), resume=True)


def curves_s2(key: str, n: int | str, N: int | str) -> None:
    """Writes fine_s2_<key>.npz with n points per direction and Hermite degree N; resumable in 3D."""
    d, n, N = len(UNIT[key]), int(n), int(N)
    c = ActiveCellIter(d, n, N)
    Fg = tilts(FINE_CURVES["F_step_2d_s2"]) if d == 2 else F3D
    resumable(f"fine_s2_{key}.npz", key, Fg, lambda F: c.solve(F, D, S, TAU["s2"]), resume=d == 3, n=n, N=N)


def _low_point(task: tuple[str, float]) -> tuple[str, float, tuple[Array, Array]]:
    """One point (key, F) of refine_s2_lowF."""
    key, F = task
    return key, F, ActiveCellIter(3, LOW["n"], LOW["N"]).solve(F * UNIT[key], D, S, TAU["s2"])


def refine_s2_lowF(workers: int | str, threads: str = "1") -> None:
    """Replaces the 3D points of scenario 2 at small tilt by those of the finer grid."""
    with Pool(int(workers)) as pool:
        for key, F, (v, M) in pool.imap_unordered(_low_point, [(k, F) for F in LOW["F"] for k in ("3d_100", "3d_111")]):
            fname = f"fine_s2_{key}.npz"
            f = dict(np.load(rp(fname)))
            i = np.where(np.isclose(f["F"], F))[0][0]
            f["v"][i], f["D"][i] = v, M
            f["n_per_F"] = f.get("n_per_F", np.full(len(f["F"]), int(f["n"])))
            f["n_per_F"][i] = LOW["n"]
            np.savez(out(fname), **f)
            progress(key, F)


PARTS: dict[str, Callable[..., None]] = {
    "1d": curves_1d,
    "2d": curves_2d,
    "3d_s1": curves_3d_s1,
    "3d_s3": curves_3d_s3,
    "s2": curves_s2,
    "s2_lowF": refine_s2_lowF,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in PARTS:
        sys.exit(__doc__)
    PARTS[sys.argv[1]](*sys.argv[2:])
