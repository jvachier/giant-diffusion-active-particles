"""Fig. 2: one trajectory per regime (tau_a = 0.05, 1, 100) at F = 0.75 < F_c, D = 0.1, v_a = 0.45.

The position x(t)/L is coloured by the active force eta(t); the dotted lines mark the potential minima. Output: fig_regimes.pdf.
"""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from figures.common.style import illustration, plt, save
from numerical.solvers.analytic_1d import A_GAUSS, L, gp
from settings import FIGURES, SIMULATION, TAU, VA, Array, D

illustration(
    **{"font.size": 11, "axes.labelsize": 13, "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10}
)


def Vp(x: Array | float) -> Array:
    """V'(x) of the Gaussian wells."""
    return -A_GAUSS * gp(np.mod(x + np.pi, L) - np.pi)


RUN = FIGURES["regimes"]
F, T, stride, dt = RUN["F"], RUN["T"], RUN["stride"], SIMULATION["run"]["dt"]
fig, axs = plt.subplots(3, 1, figsize=(4.6, 6.2), sharex=True)
for ax, (scen, tau), lab in zip(axs, TAU.items(), ("(a)", "(b)", "(c)")):
    rng = np.random.default_rng(RUN["seed"])
    n = int(T / dt)
    x, eta = 0.0, 0.0
    xs, es = [], []
    a = np.exp(-dt / tau)
    b = np.sqrt(0.5 * (1 - a * a))  # exact OU update, stationary variance 1/2
    eta = rng.normal() * np.sqrt(0.5)
    if scen == "s3":
        eta = RUN["eta0_s3"]  # start with a moderate tilt so the run shows a switch
    xi = rng.normal(size=n)
    xa = rng.normal(size=n)
    for k in range(n):
        x += (-Vp(x) + F + VA * eta) * dt + np.sqrt(2 * D * dt) * xi[k]
        eta = a * eta + b * xa[k]
        if k % stride == 0:
            xs.append(x)
            es.append(eta)
    t = np.arange(len(xs)) * dt * stride
    cells = np.array(xs) / L
    pts = np.column_stack([t, cells]).reshape(-1, 1, 2)
    seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(list(seg), cmap="coolwarm", norm=Normalize(-1.2, 1.2), linewidths=1.6)
    lc.set_array(np.array(es[:-1]))
    ax.add_collection(lc)
    ax.set_xlim(0, T)
    ax.set_ylim(cells.min() - 0.5, cells.max() + 0.5)
    for m in range(int(np.floor(cells.min())) - 1, int(np.ceil(cells.max())) + 2):
        ax.axhline(m, color="0.75", lw=0.6, ls=":")
    ax.set_ylabel(r"$x/L$")
    ax.text(
        0.02,
        0.88,
        rf"{lab} $\tau_a={tau:g}$",
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
    )
axs[-1].set_xlabel(r"$t$")
cb = fig.colorbar(lc, ax=axs, shrink=0.6, pad=0.02)
cb.set_label(r"active noise $\eta(t)$")
save(fig, "fig_regimes.pdf")
