"""Round 35: 3D theory (scenarios 2 and 3) at the exact simulated tilts that are not on the figure's tilt grid.
Same grids as the figures (run_numerical.grid): s2 n=15, N=4; s3 n=13, 8 nodes. One JSON per point; resumable.
Usage: uv run exactF3d.py WORKER NWORKERS"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from numerical.solvers.cellactive import ActiveCellIter
from numerical.solvers.celld import Cell, scenario3_nd

S = 0.45 / np.sqrt(2)
D0 = 0.1
U = {"100": np.array([1.0, 0, 0]), "111": np.ones(3) / np.sqrt(3)}
jobs = [(sc, dk, F) for sc in ("s2", "s3") for dk in ("100", "111") for F in (1.25, 1.75, 2.25, 2.75)]
w, nw = int(sys.argv[1]), int(sys.argv[2])
for k, (sc, dk, F) in enumerate(jobs):
    if k % nw != w:
        continue
    tag = f"exact_{sc}_{dk}_F{F:g}"
    fn = os.path.join(HERE, f"th_{tag}.json")
    if os.path.exists(fn):
        continue
    u = U[dk]
    t0 = time.time()
    if sc == "s2":
        v, Dt = ActiveCellIter(3, 15, 4).solve(F * u, D0, S, 1.0)
        n = 15
    else:
        v, Dp, Sm = scenario3_nd(Cell(3, 13), F * u, D0, S, 8)
        Dt = Dp + 100 * Sm
        n = 13
    r = dict(scen=sc, dir=dk, F=F, n=n, v=np.asarray(v).tolist(), D=np.asarray(Dt).tolist(), seconds=time.time() - t0)
    json.dump(r, open(fn, "w"))
    print(tag, round(r["seconds"]), flush=True)
