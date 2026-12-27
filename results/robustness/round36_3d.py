"""Round 36: (A2) 3D scenario 2 at F = 0 on n = 19, 21; (A6d) 3D scenario 1 at F = 0.5, 0.55, 0.6 on n = 17, 19, 21. One JSON per point."""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.45 / np.sqrt(2)
D0 = 0.1
U = {"100": np.array([1.0, 0, 0]), "111": np.ones(3) / np.sqrt(3)}
part = sys.argv[1]
jobs = (
    [("s2", "100", 0.0, n) for n in (19, 21)]
    if part == "s2"
    else [("s1", dk, F, n) for F in (0.5, 0.55, 0.6) for dk in ("100", "111") for n in (17, 19, 21)]
)
for sc, dk, F, n in jobs:
    tag = f"r36_{sc}_{dk}_F{F:g}_n{n}"
    fn = os.path.join(HERE, f"th_{tag}.json")
    if os.path.exists(fn):
        continue
    u = U[dk]
    t0 = time.time()
    if sc == "s2":
        from numerical.solvers.cellactive import ActiveCellIter

        v, Dt = ActiveCellIter(3, n, 4).solve(F * u, D0, S, 1.0)
    else:
        from numerical.solvers.celld import Cell

        v, Dt = Cell(3, n).solve(F * u, D0 + 0.45**2 * 0.05 / 2)
    r = dict(
        scen=sc,
        dir=dk,
        F=F,
        n=n,
        v=np.asarray(v).tolist(),
        D=np.asarray(Dt).tolist(),
        D_par=float(u @ Dt @ u),
        v_par=float(np.asarray(v) @ u),
        seconds=time.time() - t0,
    )
    json.dump(r, open(fn, "w"))
    print(tag, r["D_par"], r["v_par"], round(r["seconds"]), flush=True)
