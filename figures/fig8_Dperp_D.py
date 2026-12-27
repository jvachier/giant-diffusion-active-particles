"""Fig. 8: D_perp(F) in 2D (top) and 3D (bottom) at D = 0.1 (dark) and D = 0.01 (light), one column per scenario.

Theory: D = 0.1 from the paper's fine-grid files; D = 0.01 in 2D from run_numerical.py (th_2d_D001_*.npz); 3D at
D = 0.01 has no converged theory (simulations only). Simulations: D0.1/* and D_study/sims_D001_{2d,3d}.csv;
points within two standard errors of zero are not drawn (log axis). Output: fig_Dperp_D.pdf.
"""

from typing import Any

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

from figures.common.data import UNIT, load_csv, par_perp, sims_D01, theory_D01
from figures.common.data import sim_points as simpts
from figures.common.style import COLOR, LABEL, MS, W2, letter, plt, save, shade, sim_points, theory_line
from respath import rp

DIRS = {2: ["10", "11"], 3: ["100", "111"]}
TH001 = {}
for f in ("th_2d_D001_s1.npz", "th_2d_D001_s3.npz", "th_2d_D001_s2_fine.npz"):
    try:
        z = np.load(rp(f))
        for k in z:
            if k.endswith("_D") and k != "D":
                TH001[k[:-2]] = (z["F"], z[k])
    except (FileNotFoundError, OSError):
        pass
if "10_s2_D0.01" not in TH001:  # fall back to the coarse-grid exploratory run
    z = np.load(rp("th_2d_D001_s2.npz"))
    for k in z:
        if k.endswith("_D") and k != "D":
            TH001[k[:-2]] = (z["F"], z[k])
# 2D scenario 2 at D = 0.01: n = 17 -> 25 changes D_par by a factor 6 at F = 0.5-0.6 (not converged there);
# from F = 0.7 on, n = 25 agrees with the simulations. Draw these curves only for F >= 0.7.
for k in ("10_s2_D0.01", "11_s2_D0.01"):
    if k in TH001:
        Fk, Mk = TH001[k]
        m = Fk >= 0.7 - 1e-9
        TH001[k] = (Fk[m], Mk[m])
SIM001 = {2: load_csv("sims_D001_2d.csv"), 3: load_csv("sims_D001_3d.csv")}

YLIM = {"s1": (1e-5, 0.3), "s2": (1e-4, 0.6), "s3": (0.05, 30)}  # per scenario: the data fill each panel


def SH(sc: str, D: float) -> tuple[float, float, float]:
    """Shade of the scenario colour for D."""
    return shade(sc, D, 0.004, 0.1)  # D = 0.01 lighter than D = 0.1, but still saturated


LW = {0.1: 1.3, 0.01: 2.1}
fig, axs = plt.subplots(2, 3, figsize=(W2, 5.0), sharex=True, sharey="col", layout="constrained")
for r, d in enumerate((2, 3)):
    for c, sc in enumerate(("s1", "s2", "s3")):
        ax = axs[r, c]
        for dk in DIRS[d]:
            u = UNIT[dk]
            for D in (0.1, 0.01):
                col = SH(sc, D)
                if D == 0.1:
                    F, V, M = theory_D01(dk, sc)
                    sm = sims_D01(dk, sc)
                else:
                    F, M = TH001.get(f"{dk}_{sc}_D0.01", (None, None))
                    S = SIM001[d]
                    m = np.where((S["dir"].astype(str) == str(float(dk))) & (S["scen"] == sc))[0]
                    best: dict[float, int] = {}
                    for i in m:
                        k = round(S["Fmag"][i], 3)
                        if k not in best or S["T"][i] > S["T"][best[k]]:
                            best[k] = i
                    sm = simpts(S, np.array([best[k] for k in sorted(best)], int), dk)
                if F is not None:
                    pp = np.array([par_perp(x, u) for x in M])
                    y = pp[:, 1]
                    ok = (y > 1e-5) & ((pp[:, 0] > 1e-3) | (D == 0.1))  # D = 0.01, trapped particle: solver round-off
                    theory_line(ax, F[ok], y[ok], sc, dk, color=col, lw=LW[D])
                ok = sm["perp"] > 2 * sm["eperp"]
                sim_points(ax, sm["F"][ok], sm["perp"][ok], sm["eperp"][ok], sc, d, dk, color=col)
        if sc == "s1":
            ax.text(
                0.96,
                0.05,
                r"$D=0.01$: $D_\perp<10^{-5}$" if d == 2 else r"$D=0.01$: not resolved",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=SH(sc, 0.01),
                bbox=dict(fc="white", ec="none", pad=1),
            )
        ax.set_yscale("log")
        ax.set_ylim(*YLIM[sc])
        ax.set_xlim(0, 3)
        letter(ax, "abcdef"[3 * r + c])
        if r == 0:
            ax.set_title(LABEL[sc], color=COLOR[sc], fontsize=9)
        if r == 1:
            ax.set_xlabel(r"$F$")
        if c == 0:
            ax.set_ylabel(rf"$D_\perp$   ({d}D)")
for ax in axs.flat:
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
SC = ("s1", "s2", "s3")
dark = tuple(Line2D([], [], color=SH(sc, 0.1), lw=2.2) for sc in SC)
light = tuple(Line2D([], [], color=SH(sc, 0.01), lw=2.2) for sc in SC)
hand: list[Any] = [  # tuples: several lines in one entry (HandlerTuple)
    dark,
    light,
    Line2D([], [], color="0.3", ls="-", label="theory, axis tilt [10], [100]"),
    Line2D([], [], color="0.3", ls="--", label="theory, diagonal tilt [11], [111]"),
    (
        Line2D([], [], color="0.3", ls="none", marker="s", ms=MS),
        Line2D([], [], color="0.3", ls="none", marker="^", ms=MS),
    ),
    (
        Line2D([], [], color="0.3", ls="none", marker="s", ms=MS, mfc="white"),
        Line2D([], [], color="0.3", ls="none", marker="^", ms=MS, mfc="white"),
    ),
]
labels = [
    r"$D=0.1$ (dark shades)",
    r"$D=0.01$ (light shades)",
    "theory, axis tilt [10], [100]",
    "theory, diagonal tilt [11], [111]",
    "simulation, axis tilt (2D, 3D)",
    "simulation, diagonal tilt (2D, 3D)",
]
fig.legend(
    hand,
    labels,
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
    loc="outside upper center",
    ncol=3,
    frameon=False,
    handlelength=3.0,
    columnspacing=1.6,
    fontsize=8,
)
save(fig, "fig_Dperp_D.pdf")
