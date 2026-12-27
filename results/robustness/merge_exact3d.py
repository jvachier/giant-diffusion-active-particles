"""Collect th_exact_*.json into results/numerical/exact_3d.npz (read by figures/common/data.py)."""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for sc in ("s2", "s3"):
    for dk in ("100", "111"):
        R = sorted(
            (json.load(open(f)) for f in glob.glob(os.path.join(HERE, f"th_exact_{sc}_{dk}_F*.json"))),
            key=lambda r: r["F"],
        )
        if not R:
            continue
        k = f"3d_{dk}_{sc}"
        out[k + "_F"] = np.array([r["F"] for r in R])
        out[k + "_v"] = np.array([r["v"] for r in R])
        out[k + "_D"] = np.array([r["D"] for r in R])
        print(k, out[k + "_F"])
np.savez(os.path.join(HERE, "..", "numerical", "exact_3d.npz"), **out)
