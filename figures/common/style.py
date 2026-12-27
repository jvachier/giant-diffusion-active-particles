"""One visual language for every figure of the paper. Importing it sets the matplotlib defaults.

Encoding (the same physical quantity always looks the same):
  colour        = scenario:  passive black, scenario 1 blue, scenario 2 orange, scenario 3 green
  shade         = thermal diffusion coefficient D (light = small D, dark = large D), within the scenario colour (shade())
  line style    = tilt direction: solid along a lattice axis (and in 1D), dashed along the diagonal
  marker shape  = dimension: 1D circle, 2D square, 3D triangle
  theory        = lines;  simulations = markers of the same colour (filled: axis tilt / 1D, open: diagonal tilt),
                  with error bars (standard errors)
  (no F_c reference line: F_c depends on the tilt direction)
Sizes: single column 3.4 in, double column 7.0 in (revtex), fonts 8-9 pt at print size.
"""

from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from respath import RES
from settings import TAU, Array

OUT = RES.parent / "paper" / "rewrite" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
W1, W2 = 3.4, 7.0

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "mathtext.fontset": "cm",
        "savefig.dpi": 300,
    }
)

COLOR = {"passive": "k", "s1": "#1f77b4", "s2": "#ff7f0e", "s3": "#2ca02c"}
LABEL = {
    "passive": r"passive, $v_a=0$",
    "s1": rf"scenario 1, $\tau_a={TAU['s1']:g}$",
    "s2": rf"scenario 2, $\tau_a={TAU['s2']:g}$",
    "s3": rf"scenario 3, $\tau_a={TAU['s3']:g}$",
}
LS = {"1d": "-", "10": "-", "100": "-", "11": "--", "111": "--"}
MARK = {1: "o", 2: "s", 3: "^"}
DIAG = {"11", "111"}
MS = 3.8
DIRLABEL = {"1d": "1D", "10": "[10]", "11": "[11]", "100": "[100]", "111": "[111]"}


def shade(scen: str, D: float, Dmin: float = 0.01, Dmax: float = 1.0) -> tuple[float, float, float]:
    """Scenario colour, light for small D and dark for large D (log scale)."""
    t = 0.0 if Dmax == Dmin else (np.log10(D) - np.log10(Dmin)) / (np.log10(Dmax) - np.log10(Dmin))
    base = np.array(to_rgb(COLOR[scen]))
    light, dark = 0.55 * base + 0.45, 0.55 * base  # mix with white / black
    r, g, b = light + (dark - light) * np.clip(t, 0, 1)
    return r, g, b


def theory_line(ax: Axes, F: Array, y: Array, scen: str, dk: str = "1d", color: Any = None, **kw: Any) -> list[Line2D]:
    """Draws a numerical curve in the style of its scenario and direction."""
    return ax.plot(F, y, color=color or COLOR[scen], ls=LS[dk], zorder=3, **kw)


def sim_points(
    ax: Axes,
    F: Array,
    y: Array,
    e: Array,
    scen: str,
    d: int,
    dk: str = "1d",
    color: Any = None,
    **kw: Any,
) -> ErrorbarContainer:
    """Draws simulated points with error bars in the style of their scenario, dimension d and direction."""
    c = color or COLOR[scen]
    return ax.errorbar(
        F,
        y,
        e,
        ls="none",
        marker=MARK[d],
        ms=MS,
        mfc="white" if dk in DIAG else c,
        mec=c,
        mew=0.9,
        ecolor=c,
        elinewidth=0.7,
        capsize=0,
        zorder=4,
        **kw,
    )


def fc_line(ax: Axes) -> None:
    """Marks F = 1."""
    ax.axvline(1.0, color="0.65", lw=0.7, ls="--", zorder=1)


def letter(ax: Axes, s: str, x: float = 0.04, y: float = 0.95, **kw: Any) -> None:
    """Writes the panel letter (s)."""
    ax.text(x, y, f"({s})", transform=ax.transAxes, va="top", ha="left", fontsize=9, **kw)


def illustration(**rc: Any) -> None:
    """Figs. 1 and 2 are drawings with their own sizes: matplotlib defaults plus rc instead of the settings above."""
    matplotlib.rcdefaults()
    settings: dict[Any, Any] = {"pdf.fonttype": 42, "savefig.bbox": "tight", **rc}
    plt.rcParams.update(settings)


def save(fig: Figure, name: str) -> None:
    """Writes the figure to the folder of the paper and closes it."""
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)
