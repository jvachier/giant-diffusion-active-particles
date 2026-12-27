"""1D peak of D_eff over the tilt against the persistence time tau_a (D = 0.1, v_a = 0.45).

Theory: numerical/tau_scan.py (results/numerical/tau_scan_1d.npz). Simulations: simulation/plans/tau_scan_1d.csv, peak and F*
from a weighted parabola through the 5 highest of 9 tilts (results/robustness/tau_scan_summary.py writes the same numbers).
(a) max_F D_eff / passive max; (b) tilt F* of the maximum. Scenario lines only where they are within 5% of the
general expression (scenario 1: tau_a <= 1.4; scenario 3: tau_a >= 3). Output: fig_tau_scan.pdf.
"""

import glob
import os

import numpy as np

from figures.common.data import fit_peak, load_tau_run
from figures.common.style import COLOR, TAU, W1, letter, plt, save
from respath import RES, rp
from settings import FIGURES, SIMULATION

RANGE, PLAN = FIGURES["tau_scan"], SIMULATION["plan_tau_scan"]

z = np.load(rp("tau_scan_1d.npz"))
t = z["tau"]
p0 = float(z["passive_peak"])
rng = np.random.default_rng(FIGURES["peak_fit"]["seed"])
peaks = []
SIM = RES / "sims" / "tau_scan_1d"
for fn in glob.glob(str(SIM / "sim_tau*_T*.csv")):
    tau, T = float(os.path.basename(fn).split("_T")[0][7:]), float(fn.split("_T")[1][:-4])
    if T == max(PLAN["T_min"], PLAN["T_over_tau"] * tau):
        (Fs, pk), (dF, dpk) = fit_peak(*load_tau_run(fn), rng)
        peaks.append((tau, Fs, dF, pk, dpk))
sims = np.array(sorted(peaks))
fig, axs = plt.subplots(2, 1, figsize=(W1, 4.2), sharex=True, layout="constrained")
for ax, q in ((axs[0], "peak"), (axs[1], "Fstar")):
    norm = p0 if q == "peak" else 1.0
    ax.plot(t, z[f"gen_{q}"] / norm, color="0.6", lw=2.4, label="general expression (numerical)", zorder=3)
    m = t <= RANGE["s1_tau_max"]
    ax.plot(
        t[m],
        z[f"s1_{q}"][m] / norm,
        color=COLOR["s1"],
        ls="--",
        lw=1.3,
        label=rf"scenario-1 formula, $\tau_a\leq{RANGE['s1_tau_max']:.2g}$",
        zorder=4,
    )
    m = t >= RANGE["s3_tau_min"]
    ax.plot(
        t[m],
        z[f"s3_{q}"][m] / norm,
        color=COLOR["s3"],
        ls=":",
        lw=1.6,
        label=rf"scenario-3 formula, $\tau_a\geq{RANGE['s3_tau_min']:.2g}$",
        zorder=4,
    )
    y, e = (sims[:, 3] / p0, sims[:, 4] / p0) if q == "peak" else (sims[:, 1], sims[:, 2])
    ax.errorbar(
        sims[:, 0],
        y,
        e,
        fmt="D",
        ms=2.8,
        mfc="none",
        mew=0.8,
        color="0.2",
        capsize=1.5,
        lw=0.8,
        zorder=6,
        label="simulations" if q == "peak" else None,
    )
    for sc in ("s1", "s2", "s3"):
        i = int(np.argmin(abs(np.log(t / TAU[sc]))))
        ax.plot(
            t[i],
            z[f"gen_{q}"][i] / norm,
            "o",
            ms=8.5,
            color=COLOR[sc],
            mec="white",
            mew=0.6,
            zorder=5,
            label=rf"$\tau_a={TAU[sc]:g}$ (scenario {sc[1]})" if q == "peak" else None,
        )
    ax.set_xscale("log")
axs[0].set_yscale("log")
axs[0].set_ylabel(r"$\max_F D_{\mathrm{eff}}\,/\,\max_F D_{\mathrm{eff}}^{\mathrm{passive}}$")
axs[1].set_ylabel(r"$F^*$")
axs[1].set_xlabel(r"$\tau_a$")
axs[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88), handlelength=1.8)
letter(axs[0], "a")
letter(axs[1], "b")
save(fig, "fig_tau_scan.pdf")
