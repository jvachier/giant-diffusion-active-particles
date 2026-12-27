"""Round-34 blind test. Step 1 (predict): theory at parameter sets never used before, written to a time-stamped
file BEFORE any simulation. Step 2 (simulate): simulations with the paper's settings (dt = 0.005, 2x10^4 trajectories,
first half discarded), unchanged:
    simulation/build/run_sims simulation/plans/blind_test.csv
Usage: uv run results/robustness/blind_test.py predict"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [  # name, dir, unit vector, D, v_a, tau, F, method, simulation T
    ("B1_1d_tau0.5_D0.2", "1d", [1], 0.2, 0.45, 0.5, 0.8, "general 1D (K=32, N=30)", 2e4),
    ("B2_1d_va0.3_tau2", "1d", [1], 0.1, 0.30, 2.0, 1.1, "general 1D (K=32, N=30)", 2e4),
    ("B3_2d_11_s2_F1.2", "11", [1, 1], 0.1, 0.45, 1.0, 1.2, "general 2D (n=17, N=8)", 600),
    ("B4_3d_100_s3_F0.75", "100", [1, 0, 0], 0.1, 0.45, 100.0, 0.75, "scenario 3, 3D (n=13, 8^3 quadrature)", 1e4),
]
if __name__ == "__main__":
    if sys.argv[1:] != ["predict"]:
        sys.exit(__doc__)
    out = []
    for name, dk, n_, D, va, tau, F, meth, T in SETS:
        u = np.array(n_, float) / np.linalg.norm(n_)
        s = va / np.sqrt(2)
        t0 = time.time()
        if dk == "1d":
            from numerical.solvers.cell1d import solve

            v, De, _ = solve("gauss", F, D, s, tau, K=32, N=30)
            par, perp, vm = De, None, v
        elif tau < 50:
            from numerical.solvers.cellactive import ActiveCell

            v, Dt = ActiveCell(2, 17, 8).solve(F * u, D, s, tau)
            par = u @ Dt @ u
            perp = np.trace(Dt) - par
            vm = np.linalg.norm(v)
        else:
            from numerical.solvers.celld import Cell, scenario3_nd

            v, Dp, Sm = scenario3_nd(Cell(3, 13), F * u, D, s, 8)
            Dt = Dp + tau * Sm
            par = u @ Dt @ u
            perp = (np.trace(Dt) - par) / 2
            vm = np.linalg.norm(v)
        r = dict(
            name=name,
            dir=dk,
            D=D,
            va=va,
            tau=tau,
            F=F,
            method=meth,
            v=float(vm),
            D_par=float(par),
            D_perp=None if perp is None else float(perp),
            seconds=round(time.time() - t0, 1),
        )
        out.append(r)
        print(r, flush=True)
    fn = os.path.join(HERE, time.strftime("blind_predictions_%Y-%m-%dT%H%M%S.json"))
    json.dump(dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), predictions=out), open(fn, "w"), indent=1)
    print("wrote", fn)
