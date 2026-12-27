"""2D scenario 3 at D = 0.01: n = 49 (Fig. 8 grid) against n = 65, at F = 1.2 along [10] and [11] (12 nodes)."""

import json
import os

import numpy as np

from numerical.solvers.celld import Cell, scenario3_nd

S = 0.45 / np.sqrt(2)
out = []
for n in (49, 65):
    c = Cell(2, n)
    for dk, u in (("10", np.array([1.0, 0])), ("11", np.ones(2) / np.sqrt(2))):
        v, Dp, Sm = scenario3_nd(c, 1.2 * u, 0.01, S, 12)
        Dt = Dp + 100 * Sm
        r = dict(
            n=n,
            dir=dk,
            F=1.2,
            D_par=float(u @ Dt @ u),
            D_perp=float(np.trace(Dt) - u @ Dt @ u),
            v=float(np.linalg.norm(v)),
        )
        out.append(r)
        print(r, flush=True)
json.dump(
    out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r36_2d_D001_s3_conv.json"), "w"), indent=1
)
