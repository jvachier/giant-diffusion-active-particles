"""Fig. 7: theory and simulations in 1D for several thermal diffusion coefficients (v_a = 0.45, Gaussian wells).

Row 1: D_eff(F) for scenarios 1, 2, 3, D = 0.01 ... 1 (shade of the scenario colour: light = small D).
Row 2: (d) max_F D_eff vs D, (e) the tilt F* of the maximum, (f) the maximum relative to the passive one.
Data: results/numerical/th_1d_D.npz, th_1d_peak.npz (numerical/run_numerical.py), results/sims/D_study/sims_1d.csv
(simulation/plans/D_study_1d.csv). Output: fig_D_1d.pdf (double column).
"""

from typing import Any

import numpy as np

from figures.common.data import load_csv
from figures.common.style import COLOR, LABEL, MARK, W2, letter, plt, save, shade
from respath import rp
from settings import Array

z = np.load(rp("th_1d_D.npz"))
F = z["F"]
DS = z["D"]
pk = np.load(rp("th_1d_peak.npz"))
DP = pk["D"]
S: dict[str, Array] | None
try:
    S = load_csv("sims_1d.csv")
except (FileNotFoundError, IndexError):
    S = None

fig, axs = plt.subplots(2, 3, figsize=(W2, 4.9), layout="constrained")
for ax, sc, l in zip(axs[0], ("s1", "s2", "s3"), "abc"):
    for D in DS:
        c = shade(sc, D)
        ax.plot(F, z[f"1d_{sc}_D{D:g}_D"][:, 0, 0], color=c, label=rf"$D={D:.2g}$", zorder=3)
        if S is not None:
            m = (S["scen"] == sc) & np.isclose(S["D"], D, rtol=1e-3)
            if m.any():
                o = np.argsort(S["Fmag"][m])
                ax.errorbar(
                    S["Fmag"][m][o],
                    S["Dxx"][m][o],
                    S["Dxx_err"][m][o],
                    ls="none",
                    marker=MARK[1],
                    ms=3.2,
                    mfc=c,
                    mec=c,
                    ecolor=c,
                    elinewidth=0.7,
                    zorder=4,
                )
    ax.set_yscale("log")
    ax.set_xlim(0, 3)
    ax.set_xlabel(r"$F$")
    ax.set_title(LABEL[sc], color=COLOR[sc], fontsize=9)
    letter(ax, l, x=0.85, y=0.12)
    if sc != "s3":
        ax.set_ylim(1e-4, 5)
axs[0, 0].set_ylabel(r"$D_{\mathrm{eff}}$")
axs[0, 2].legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False, fontsize=7, handlelength=1.5)
for sc in ("s1", "s2", "s3", "passive"):  # passive last, on top: it nearly coincides with scenario 1
    if sc == "passive":
        kw: dict[str, Any] = dict(
            color="k", ls=":", lw=1.0, marker="D", ms=2.4, mfc="white", mec="k", mew=0.8, zorder=6
        )
    else:
        kw = dict(
            color=COLOR[sc], ls="-", lw=2.8 if sc == "s1" else 1.3, marker=MARK[1], ms=5 if sc == "s1" else 3, zorder=3
        )
    axs[1, 0].plot(DP, pk[f"1d_{sc}_peak"], label=LABEL[sc], **kw)
    axs[1, 1].plot(DP, pk[f"1d_{sc}_Fstar"], **kw)
    axs[1, 2].plot(DP, np.array(pk[f"1d_{sc}_peak"]) / np.array(pk["1d_passive_peak"]), **kw)
if S is not None:  # simulated maxima: largest simulated D_eff near the theoretical F* of each curve
    for sc in ("s1", "s2", "s3"):
        for D in DS:
            m = (S["scen"] == sc) & np.isclose(S["D"], D, rtol=1e-3)
            if m.any():
                i = np.argmax(S["Dxx"][m])
                edge = COLOR[sc]
                axs[1, 0].errorbar(
                    D,
                    S["Dxx"][m][i],
                    S["Dxx_err"][m][i],
                    marker=MARK[1],
                    ms=4.5,
                    mfc="white",
                    mec=edge,
                    ecolor=edge,
                    ls="none",
                    zorder=5,
                )
for ax in axs[1]:
    ax.set_xscale("log")
    ax.set_xlabel(r"$D$")
axs[1, 0].set_yscale("log")
axs[1, 0].set_ylabel(r"$\max_F D_{\mathrm{eff}}$")
axs[1, 1].set_ylabel(r"$F^*$")
axs[1, 2].set_yscale("log")
axs[1, 2].set_ylabel(r"$\max_F D_{\mathrm{eff}}\,/\,\max_F D_{\mathrm{eff}}^{\mathrm{passive}}$")
axs[1, 0].set_ylim(top=80)
axs[1, 2].set_ylim(top=500)
letter(axs[1, 0], "d", x=0.86, y=0.95)
letter(axs[1, 1], "e")
letter(axs[1, 2], "f", x=0.86, y=0.95)
axs[1, 0].legend(loc="center right", frameon=False, fontsize=6.8)
save(fig, "fig_D_1d.pdf")
