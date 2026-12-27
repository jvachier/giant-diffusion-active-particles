"""Fig. 1: the Gaussian-well potential and the tilt. The panels are drawn at their printed size.

(a) fig_tilt_1d.pdf: tilted potential U(x) = V(x) - F x for F = 0, 0.5, F_c = 1, 1.5.
(b) fig_tilt_2d.pdf: the 2D potential V(x, y) with the tilt directions [10] and [11].
(c) fig_tilt_3d.pdf: simple cubic lattice of wells as the isosurfaces V = -A/2 (spheres of radius sigma sqrt(2 ln 2),
    since the product of Gaussians is radial), with the tilt directions [100] and [111].
"""

import numpy as np

from figures.common.style import illustration, plt, save
from numerical.solvers.analytic_1d import A_GAUSS, SIG, L, g
from settings import Array


def wells(x: Array) -> Array:
    """Periodic sum of Gaussians g(x) for any x."""
    return g(np.mod(x + np.pi, L) - np.pi)


def tilt_1d() -> None:
    """Panel (a): the tilted potential in 1D."""
    illustration(
        **{"font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7.8, "xtick.labelsize": 8, "ytick.labelsize": 8}
    )
    x = np.linspace(-0.5 * L, 2.5 * L, 1500)
    fig, ax = plt.subplots(figsize=(2.3, 1.85))
    cols = plt.cm.Purples(np.linspace(0.4, 1.0, 4))  # neutral palette: blue/orange/green are reserved for the scenarios
    for Fv, c in zip((0, 0.5, 1.0, 1.5), cols):
        lab = r"$F=F_c=1$" if Fv == 1.0 else rf"$F={Fv:g}$"
        ax.plot(x / L, -A_GAUSS * wells(x) - Fv * x, color=c, lw=1.4, label=lab)
    ax.set_xlabel(r"$x/L$")
    ax.set_ylabel(r"$U(x)=V(x)-Fx$")
    ax.legend(loc="lower left", frameon=True, handlelength=1.4, borderpad=0.3, labelspacing=0.25)
    save(fig, "fig_tilt_1d.pdf")


def tilt_2d() -> None:
    """Panel (b): the 2D potential and the tilt directions."""
    illustration(
        **{"font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 7.8, "xtick.labelsize": 9, "ytick.labelsize": 9}
    )
    s = np.linspace(-0.5 * L, 1.5 * L, 300)
    X, Y = np.meshgrid(s, s)
    V2 = -A_GAUSS * wells(X) * wells(Y)
    fig, ax = plt.subplots(figsize=(1.75, 1.75))
    cs = ax.contourf(X / L, Y / L, V2, levels=20, cmap="viridis")
    cb = fig.colorbar(cs, ax=ax, ticks=[-2, -1, 0], pad=0.04)
    cb.set_label(r"$V(x,y)$", labelpad=1)
    ax.annotate("", xy=(1.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5))
    ax.annotate(
        "", xy=(0.75, 0.75), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5, ls="--")
    )
    ax.text(0.55, -0.12, r"$\mathbf{n}=[10]$", color="white", fontsize=9, ha="center", va="top")
    ax.text(0.52, 0.30, r"$\mathbf{n}=[11]$", color="white", fontsize=9, ha="left")
    ax.set_xlabel(r"$x/L$")
    ax.set_ylabel(r"$y/L$")
    ax.set_aspect("equal")
    save(fig, "fig_tilt_2d.pdf")


def tilt_3d() -> None:
    """Panel (c): the cubic lattice of wells."""
    illustration(**{"font.size": 7.5})
    R = SIG * np.sqrt(2 * np.log(2)) / L  # in units of L
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
    fig = plt.figure(figsize=(2.35, 2.2))
    ax = fig.add_subplot(projection="3d")
    for i in range(2):
        for j in range(2):
            for k in range(2):
                ax.plot_surface(
                    i + R * np.cos(u) * np.sin(v),
                    j + R * np.sin(u) * np.sin(v),
                    k + R * np.cos(v),
                    color="0.55",
                    alpha=0.3,
                    linewidth=0,
                    shade=True,
                )
    for a in (0, 1):  # edges of the unit cell
        for b in (0, 1):
            for p in ((a, b, None), (a, None, b), (None, a, b)):
                xyz = [[c, c] if c is not None else [0, 1] for c in p]
                ax.plot(*xyz, color="0.6", lw=0.7)
    ax.quiver(0, 0, 0, 1, 0, 0, color="k", lw=1.4, arrow_length_ratio=0.12)
    ax.quiver(0, 0, 0, 1, 1, 1, color="k", lw=1.4, ls="--", arrow_length_ratio=0.1)
    ax.text(0.30, -0.05, -0.42, r"$[100]$", color="k")
    ax.text(0.75, 0.9, 1.25, r"$[111]$", color="k")
    ax.set_xlabel(r"$x/L$", labelpad=-8)
    ax.set_ylabel(r"$y/L$", labelpad=-8)
    ax.set_zlabel(r"$z/L$", labelpad=-8)
    ax.tick_params(pad=-3)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_zticks([0, 1])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-60)
    save(fig, "fig_tilt_3d.pdf")


if __name__ == "__main__":
    tilt_1d()
    tilt_2d()
    tilt_3d()
