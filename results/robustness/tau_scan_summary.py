"""Numerical results vs Langevin simulations for the 1D tau_a scan (D = 0.1, v_a = 0.45): the numbers quoted with Fig. 6.
Reads results/numerical/tau_scan_1d.npz and results/sims/tau_scan_1d/*.csv. Simulated peak and F*: weighted parabola
through the 5 highest points, error by resampling the points within their error bars (400 draws).
Output: results/sims/tau_scan_1d/summary.txt. Usage: uv run results/robustness/tau_scan_summary.py"""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from figures.common.data import fit_peak, load_tau_run
from numerical.solvers.cell1d import solve
from respath import RES
from settings import FIGURES, NUMERICAL, D, S

SIM = RES / "sims" / "tau_scan_1d"
z = np.load(RES / "numerical" / "tau_scan_1d.npz")
p0 = float(z["passive_peak"])


def th(a):
    F, tau = a
    return solve("gauss", F, D, S, tau, **NUMERICAL["general_1d"])[1]


if __name__ == "__main__":
    rng = np.random.default_rng(FIGURES["peak_fit"]["seed"])
    taus = sorted({float(os.path.basename(f).split("_T")[0][7:]) for f in glob.glob(str(SIM / "sim_tau*_T*.csv"))})
    rows, lines, pts = [], [], []
    for tau in taus:
        fs = sorted(glob.glob(str(SIM / f"sim_tau{tau:g}_T*.csv")), key=lambda f: float(f.split("_T")[1][:-4]))
        if len(fs) < 3:
            continue
        F, y, e = load_tau_run(fs[-1])
        pts.append((tau, F, y, e))
        (Fs, pk), (dF, dpk) = fit_peak(F, y, e, rng)
        conv = [load_tau_run(f) for f in fs]
        j = np.argmax(y)
        rows.append((tau, Fs, dF, pk, dpk))
        lines.append((tau, [os.path.basename(f) for f in fs], [(c[1][j], c[2][j]) for c in conv], F[j]))
    with ProcessPoolExecutor(2) as ex:
        T = [list(ex.map(th, [(f, tau) for f in F])) for tau, F, y, e in pts]
    o = []
    o.append("tau  F*_sim  peak_sim/passive   F*_theory  peak_theory/passive   (sim-theory)/theory at peak")
    for tau, Fs, dF, pk, dpk in rows:
        ft, pt = (
            np.interp(np.log(tau), np.log(z["tau"]), z["gen_Fstar"]),
            np.interp(np.log(tau), np.log(z["tau"]), z["gen_peak"]),
        )
        o.append(
            f"{tau:6g}  {Fs:.3f}+-{dF:.3f}  {pk / p0:.3f}+-{dpk / p0:.3f}   {ft:.3f}  {pt / p0:.3f}   {(pk - pt) / pt * 100:+.1f}% +- {dpk / pt * 100:.1f}%"
        )
    o.append("\nPointwise: z = (sim - theory)/err over the 9 tilts (T = longest run)")
    for (tau, F, y, e), t in zip(pts, T):
        zz = (y - np.array(t)) / e
        o.append(
            f"{tau:6g}  max|z| {np.abs(zz).max():.1f}  rms z {np.sqrt((zz**2).mean()):.2f}  max rel dev {np.abs((y - np.array(t)) / np.array(t)).max() * 100:.1f}%"
        )
    o.append("\nConvergence in the observation time (D_eff at the highest simulated point, runs T/4, T/2, T)")
    for tau, names, vals, Fj in lines:
        o.append(
            f"{tau:6g}  F={Fj:.3f}  "
            + "  ".join(f"{n.split('_T')[1][:-4]}: {v:.4f}+-{er:.4f}" for n, (v, er) in zip(names, vals))
        )
    txt = "\n".join(o)
    print(txt)
    open(SIM / "summary.txt", "w").write(txt + "\n")
