"""Peak of D_eff over the tilt against tau_a, in 1D (D = 0.1, v_a = 0.45, Gaussian wells).

General expression (cell1d, K=32, N=30: converged to 6 digits for 0.01 <= tau <= 100), compared with the
scenario-1 formula (Reimann with D + D_a) and the scenario-3 formula (Hermite form). Output: results/numerical/tau_scan_1d.npz

    uv run numerical/tau_scan.py                       all tau_a (1 worker process)
    uv run numerical/tau_scan.py --add 0.5 5           add values without recomputing the others
"""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from scipy.optimize import minimize_scalar

from numerical.solvers.analytic_1d import FINE, v_deff
from numerical.solvers.cell1d import solve
from numerical.solvers.scenario3_1d import Passive, scen3_hermite
from respath import RES, unused
from settings import NUMERICAL, Array, D, S, active_diffusion

SCAN, GENERAL = NUMERICAL["tau_scan"], NUMERICAL["general_1d"]
_log, _F = SCAN["tau_log"], SCAN["F"]
TAUS = np.unique(
    np.round(
        np.concatenate([np.logspace(np.log10(_log["min"]), np.log10(_log["max"]), _log["points"]), SCAN["tau_extra"]]),
        6,
    )
)
FG = np.round(np.arange(_F["min"], _F["max"] + _F["step"] / 2, _F["step"]), 3)
XATOL = NUMERICAL["run"]["peak_F_tolerance"]


@cache
def passive() -> Passive:
    """The passive table for scenario 3, loaded once per worker."""
    return Passive("gauss", D)


def deff(kind: str, tau: float, F: float) -> float:
    """D_eff of one formula: gen (general expression), s1 or s3 (scenario formulas)."""
    if kind == "gen":
        return solve("gauss", F, D, S, tau, GENERAL["K"], GENERAL["N"])[1]
    if kind == "s1":
        return v_deff(F, D + active_diffusion(tau), "gauss", **FINE)[1]
    return scen3_hermite(passive(), F, S, tau)[1]


def peak(a: tuple[str, float]) -> tuple[float, float]:
    """Tilt F* and value of the maximum of D_eff. a = (formula, tau_a)."""
    kind, tau = a
    y = np.array([deff(kind, tau, F) for F in FG])
    i = int(np.argmax(y))
    lo, hi = FG[max(i - 1, 0)], FG[min(i + 1, len(FG) - 1)]
    r = minimize_scalar(lambda F: -deff(kind, tau, F), bounds=(lo, hi), method="bounded", options={"xatol": XATOL})
    return (r.x, -r.fun) if -r.fun >= y[i] else (FG[i], y[i])


def scan(taus: Sequence[float] | Array, workers: int) -> dict[str, Array]:
    """Peak and F* of the three formulas at each tau_a: {gen,s1,s3}_{Fstar,peak}."""
    kinds = ("gen", "s1", "s3")
    with ProcessPoolExecutor(workers) as ex:
        r = np.array(list(ex.map(peak, [(k, t) for k in kinds for t in taus]))).reshape(len(kinds), len(taus), 2)
    return {f"{k}_{q}": r[j, :, c] for j, k in enumerate(kinds) for c, q in enumerate(("Fstar", "peak"))}


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", type=float, nargs="+", metavar="TAU", help="add these tau_a to the existing file")
    a = ap.parse_args()
    fn = RES / "numerical" / "tau_scan_1d.npz"
    if a.add:
        o = dict(np.load(fn))
        new = [t for t in a.add if not np.any(np.isclose(o["tau"], t))]
        if not new:
            sys.exit("these tau_a are already in the file")
        tau = np.concatenate([o["tau"], new])
        order = np.argsort(tau)
        o["tau"] = tau[order]
        for key, y in scan(new, workers=SCAN["workers_add"]).items():
            o[key] = np.concatenate([o[key], y])[order]
    else:
        unused(fn)
        o = {"tau": TAUS, **scan(TAUS, workers=SCAN["workers"])}
        p = SCAN["passive_F"]
        r = minimize_scalar(
            lambda F: -v_deff(F, D, "gauss", **FINE)[1],
            bounds=(p["min"], p["max"]),
            method="bounded",
            options={"xatol": p["tolerance"]},
        )
        o["passive_peak"], o["passive_Fstar"] = -r.fun, r.x
    np.savez(fn, **o)
    print("saved", fn)
    for i, t in enumerate(o["tau"]):
        cells = "   ".join(f"{k} {o[k + '_peak'][i]:8.4f} @ {o[k + '_Fstar'][i]:.3f}" for k in ("gen", "s1", "s3"))
        print(f"tau={t:8.3f}  {cells}")
    print("passive", o["passive_peak"], o["passive_Fstar"])


if __name__ == "__main__":
    main()
