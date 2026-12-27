"""Round-34 robustness checks on the theory (light, resumable, one JSON per item in results/robustness/).
1D: general expression (exact for any tau) vs the scenario-1 and scenario-3 curves of Figs. 3-5 at the simulated tilts.
3D: scenario 1 at low tilt on finer grids; 3D curves at the exact simulated tilt where Figs. 3-5 interpolate."""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.45 / np.sqrt(2)
D0 = 0.1


def done(tag):
    return os.path.exists(os.path.join(HERE, f"th_{tag}.json"))


def save(tag, r):
    json.dump(r, open(os.path.join(HERE, f"th_{tag}.json"), "w"), indent=1)
    print(tag, r, flush=True)


part = sys.argv[1]
if part == "1d":
    from figures.common.data import theory_D01
    from numerical.solvers.cell1d import solve

    for sc, tau, Fs in (("s3", 100.0, (0.25, 0.5, 1.0, 1.5)), ("s1", 0.05, (0.5, 1.0, 1.5))):
        tag = f"1d_general_{sc}"
        if done(tag):
            continue
        Fg, V, M = theory_D01("1d", sc)
        out = []
        for F in Fs:
            v, De, _ = solve("gauss", F, D0, S, tau, K=32, N=30)
            out.append(
                dict(
                    F=F,
                    v_general=float(v),
                    D_general=float(De),
                    v_curve=float(np.interp(F, Fg, V[:, 0])),
                    D_curve=float(np.interp(F, Fg, M[:, 0, 0])),
                )
            )
        save(tag, out)
elif part == "3d_s1_lowF":
    from numerical.solvers.celld import Cell

    for dk, n_ in (("100", [1, 0, 0]), ("111", [1, 1, 1])):
        u = np.array(n_, float) / np.linalg.norm(n_)
        for F in (0.0, 0.25):
            for n in (17, 19, 21):
                tag = f"3d_s1_{dk}_F{F:g}_n{n}"
                if done(tag):
                    continue
                t0 = time.time()
                v, Dt = Cell(3, n).solve(F * u, D0 + 0.45**2 * 0.05 / 2)
                save(tag, dict(dir=dk, F=F, n=n, D_par=float(u @ Dt @ u), v_par=float(v @ u), seconds=time.time() - t0))
elif part == "3d_exactF":
    from numerical.solvers.cellactive import ActiveCellIter
    from numerical.solvers.celld import Cell, scenario3_nd

    u = np.ones(3) / np.sqrt(3)
    for sc, F, n in (("s2", 1.75, 15), ("s3", 2.25, 13), ("s3", 1.75, 13)):
        tag = f"3d_{sc}_111_F{F:g}_n{n}"
        if done(tag):
            continue
        t0 = time.time()
        if sc == "s2":
            v, Dt = ActiveCellIter(3, n, 4).solve(F * u, D0, S, 1.0)
        else:
            v, Dp, Sm = scenario3_nd(Cell(3, n), F * u, D0, S, 8)
            Dt = Dp + 100 * Sm
        save(
            tag,
            dict(
                scen=sc,
                F=F,
                n=n,
                D_par=float(u @ Dt @ u),
                D_perp=float((np.trace(Dt) - u @ Dt @ u) / 2),
                v=float(np.linalg.norm(v)),
                seconds=time.time() - t0,
            ),
        )
