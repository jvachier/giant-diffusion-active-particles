"""Robustness review (round 34; round 35: 3D exact tilts, 3D scenario 1 only for F >= 0.5): theory vs simulation, point by point, Figs. 3-5 (D = 0.1, v_a = 0.45)."""

import json
import os

import numpy as np

from figures.common.data import UNIT, par_perp, sims_D01, theory_D01

rows = []
for dk in ("1d", "10", "11", "100", "111"):
    for sc in ("s1", "s2", "s3"):
        Fg, V, M = theory_D01(dk, sc)
        n = UNIT[dk]
        th = np.array([par_perp(M[i], n) for i in range(len(Fg))])
        thv = np.linalg.norm(V, axis=1)
        S = sims_D01(dk, sc)
        for j, F in enumerate(S["F"]):
            if F < Fg.min() - 1e-9:
                continue  # no theory shown there (3D scenario 1 below F = 0.5)
            k = np.argmin(abs(Fg - F))
            exact = abs(Fg[k] - F) < 1e-6
            interp = lambda y: y[k] if exact else np.interp(F, Fg, y)
            for q, y, e, t in (
                ("par", S["par"][j], S["epar"][j], interp(th[:, 0])),
                ("perp", S["perp"][j], S["eperp"][j], interp(th[:, 1]) if len(n) > 1 else np.nan),
                ("v", S["v"][j], S["ev"][j], interp(thv)),
            ):
                if np.isnan(t) or e <= 0:
                    continue
                rows.append(
                    dict(
                        dir=dk,
                        scen=sc,
                        F=float(F),
                        q=q,
                        sim=float(y),
                        err=float(e),
                        th=float(t),
                        z=float((y - t) / e),
                        exact_F=bool(exact),
                    )
                )
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "zscores_D01.json"), "w"), indent=0)
z = np.array([r["z"] for r in rows])
print(
    len(rows),
    "points; |z|<1:",
    np.mean(abs(z) < 1).round(2),
    "|z|<2:",
    np.mean(abs(z) < 2).round(2),
    "|z|<3:",
    np.mean(abs(z) < 3).round(2),
)
for q in ("par", "perp", "v"):
    zz = np.array([r["z"] for r in rows if r["q"] == q])
    print(q, len(zz), "mean z", zz.mean().round(2), "frac|z|>3", np.mean(abs(zz) > 3).round(2))
print("\n|z|>3:")
for r in sorted(rows, key=lambda r: -abs(r["z"])):
    if abs(r["z"]) > 3:
        print(
            f"{r['dir']:>4} {r['scen']} F={r['F']:<5g} {r['q']:<4} sim={r['sim']:.5g}±{r['err']:.2g} th={r['th']:.5g} z={r['z']:+.1f} rel={(r['sim'] - r['th']) / r['th']:+.3f}{'' if r['exact_F'] else ' (interp)'}"
        )
