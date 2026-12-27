"""Figs. 3-5 of the paper (D = 0.1, v_a = 0.45): rows = scenarios, columns = dimensions.

  fig_grid_Dpar.pdf : D_eff (1D) and D_par (2D, 3D);  fig_grid_Dperp.pdf : D_perp (2D, 3D);  fig_grid_v.pdf : |<v>|/F.
Style from style.py: colour = scenario, solid/dashed = axis/diagonal tilt, marker = dimension, open = diagonal.
"""

import numpy as np
from matplotlib.lines import Line2D

from figures.common.data import UNIT, par_perp, sims_D01, theory_D01
from figures.common.style import COLOR, LABEL, MARK, MS, TAU, W2, letter, plt, save, sim_points, theory_line
from settings import Array, D, active_diffusion

Panel = list[tuple[str, dict[str, Array], dict[str, Array]]]  # direction, theory, simulations

DIRS = {1: ["1d"], 2: ["10", "11"], 3: ["100", "111"]}


def curves(d: int, scen: str) -> Panel:
    """Numerical curves and simulated points of a scenario, for each direction of dimension d."""
    out = []
    for dk in DIRS[d]:
        F, V, M = theory_D01(dk, scen)
        n = UNIT[dk]
        P = np.array([par_perp(m, n) for m in M])
        out.append((dk, dict(F=F, par=P[:, 0], perp=P[:, 1], v=np.linalg.norm(V, axis=1)), sims_D01(dk, scen)))
    return out


DATA = {(d, s): curves(d, s) for d in (1, 2, 3) for s in ("s1", "s2", "s3")}


def grid(fname: str, qty: str, dims: tuple[int, ...], ylabel: str) -> None:
    """One figure: quantity qty (par, perp or v), rows = scenarios, columns = dimensions."""
    nc = len(dims)
    W = W2 if nc == 3 else W2 * 2 / 3 + 0.25
    fig, axs = plt.subplots(3, nc, figsize=(W, 6.0), sharex=True, sharey="row", layout="constrained")
    for r, s in enumerate(("s1", "s2", "s3")):
        for c, d in enumerate(dims):
            ax = axs[r, c]
            for dk, th, sm in DATA[(d, s)]:
                Ft, yt, Fs, ys, es = th["F"], th[qty], sm["F"], sm[qty], sm["e" + qty]
                if qty == "v":
                    mt, ms_ = Ft > 0.02, Fs > 0.02
                    Ft, yt = Ft[mt], yt[mt] / Ft[mt]
                    Fs, ys, es = Fs[ms_], ys[ms_] / Fs[ms_], es[ms_] / Fs[ms_]
                theory_line(ax, Ft, yt, s, dk)
                sim_points(ax, Fs, ys, es, s, d, dk)
            if qty == "par":  # free active value D + D_a (grey dashed, like F_c)
                ax.axhline(D + active_diffusion(TAU[s]), color="0.65", lw=0.9, ls="--", zorder=1)
            ax.set_xlim(0, 3)
            ax.set_xticks([0, 1, 2, 3])
            letter(ax, "abcdefghi"[nc * r + c])
            if r == 0:
                ax.set_title(f"{d}D", pad=4)
            if r == 2:
                ax.set_xlabel(r"$F$")
            if c == 0:
                ax.set_ylabel(ylabel)
            if c == nc - 1:
                ax.text(
                    1.04,
                    0.5,
                    LABEL[s],
                    transform=ax.transAxes,
                    rotation=270,
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=COLOR[s],
                )
        axs[r, 0].set_ylim(bottom=min(0, axs[r, 0].get_ylim()[0]))
    hand = [
        Line2D([], [], color="0.3", ls="-", label="theory, axis tilt (and 1D)"),
        Line2D([], [], color="0.3", ls="--", label="theory, diagonal tilt"),
    ]
    hand += [Line2D([], [], color="0.3", ls="none", marker=MARK[d], ms=MS, label=f"simulation, {d}D") for d in dims]
    hand.append(Line2D([], [], color="0.3", ls="none", marker="s", ms=MS, mfc="white", label="open: diagonal"))
    if qty == "par":
        hand.append(Line2D([], [], color="0.65", lw=0.9, ls="--", label=r"$D+D_a$"))
    fig.legend(handles=hand, loc="outside upper center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2)
    save(fig, fname)


grid("fig_grid_Dpar.pdf", "par", (1, 2, 3), r"$D_\parallel$")
grid("fig_grid_Dperp.pdf", "perp", (2, 3), r"$D_\perp$")
grid("fig_grid_v.pdf", "v", (1, 2, 3), r"$|\langle\mathbf{v}\rangle|/F$")
