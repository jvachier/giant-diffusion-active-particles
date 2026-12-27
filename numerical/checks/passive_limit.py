"""Checks the passive limit against two independent solutions, in 1D with Gaussian wells.

The general expression (cell problem in position and active noise, solvers/cell1d.py) at v_a = 0 is compared
with the closed-form result of Reimann et al., PRL 87, 010602 (2001) (solvers/analytic_1d.py), and with an
independent finite-difference solution of the passive cell problem.
Output: results/numerical/passive_check/passive_check.json
"""

import json

import numpy as np

from numerical.solvers.analytic_1d import A_GAUSS, FINE, SIG, L, v_deff
from numerical.solvers.cell1d import solve
from respath import RES, unused
from settings import CHECKS

SET = CHECKS["passive_limit"]


def fd(F: float, D: float, n: int) -> tuple[float, float]:
    """Passive drift and D_eff in 1D from finite differences on n points, independent of the other solvers."""
    h = L / n
    x = np.arange(n) * h
    gp = sum(-(x - L * j) / SIG**2 * np.exp(-0.5 * (x - L * j) ** 2 / SIG**2) for j in range(-3, 4))
    b = F + A_GAUSS * gp
    I = np.eye(n)
    Dp = (np.roll(I, 1, 1) - np.roll(I, -1, 1)) / (2 * h)
    D2 = (np.roll(I, 1, 1) - 2 * I + np.roll(I, -1, 1)) / h**2
    Lb = np.diag(b) @ Dp + D * D2
    M = Lb.T.copy()
    M[0, :] = h
    r = np.zeros(n)
    r[0] = 1
    rho = np.linalg.solve(M, r)
    v = h * rho @ b
    A2 = Lb.copy()
    A2[0, :] = h * rho
    r2 = -(b - v)
    r2[0] = 0
    phi = np.linalg.solve(A2, r2)
    return float(v), float(D * h * rho @ ((1 + Dp @ phi) ** 2))


def main() -> None:
    """Compares the three solutions and writes passive_check.json."""
    out = unused(RES / "numerical" / "passive_check" / "passive_check.json")
    rows = []
    for D in SET["D"]:
        K = SET["small_D"]["K"] if D < SET["small_D"]["below"] else SET["K"]
        for F in SET["F"]:
            vg, Dg, _ = solve("gauss", F, D, 0.0, 1.0, K, SET["N"])  # v_a = 0: eta decouples
            vr, Dr = v_deff(F, D, "gauss", **FINE)
            vf, Df = fd(F, D, SET["fd_points"]) if D >= SET["fd_D_min"] else (np.nan, np.nan)
            rows.append(
                dict(
                    D=D,
                    F=F,
                    v_general=vg,
                    D_general=Dg,
                    v_reimann=vr,
                    D_reimann=Dr,
                    v_fd=vf,
                    D_fd=Df,
                    rel_D_general_vs_reimann=abs(Dg / Dr - 1) if Dr != 0 else None,
                )
            )
            print(rows[-1], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(note=__doc__, rows=rows), indent=1))


if __name__ == "__main__":
    main()
