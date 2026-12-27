"""Exact drift and effective diffusion of a passive particle in a tilted periodic potential (1D).

Reimann et al., PRL 87, 010602 (2001) / PRE 65, 031104 (2002); mobility 1, noise strength D:

    I+(x) = (1/D) int_0^L dy exp{[V(x) - V(x-y) - F y] / D}
    I-(x) = (1/D) int_0^L dy exp{[V(x+y) - V(x) - F y] / D}
    v     = L (1 - exp(-F L / D)) / int_0^L I+(x) dx
    D_eff = D L^2 int_0^L I+(x)^2 I-(x) dx / [int_0^L I+(x) dx]^3

For the AOUP at small tau use D -> D + Da (white-noise limit). Potentials:
    cos:   V = cos x                       (F_c = 1)
    gauss: V = -A sum_n exp(-(x-2 pi n)^2 / (2 sigma^2)), sigma and F_c = max|V'| from config/model.toml, which sets A
"""

from collections.abc import Callable

import numpy as np

from settings import CRITICAL_TILT, NUMERICAL, Array, L
from settings import SIGMA as SIG

FINE, FAST, TABLE = (NUMERICAL["reimann"][k] for k in ("fine", "fast", "table"))  # quadratures {N, ny}


def g(x: Array, nimg: int = 3) -> Array:
    """Periodic sum of Gaussians of width SIG at x in [-pi, pi], with nimg images on each side."""
    return sum((np.exp(-0.5 * (x - L * n) ** 2 / SIG**2) for n in range(-nimg, nimg + 1)), np.zeros_like(x))


def gp(x: Array, nimg: int = 3) -> Array:
    """Derivative of g."""
    return sum(
        (-(x - L * n) / SIG**2 * np.exp(-0.5 * (x - L * n) ** 2 / SIG**2) for n in range(-nimg, nimg + 1)),
        np.zeros_like(x),
    )


xs = np.linspace(-np.pi, np.pi, 200001)
A_GAUSS = CRITICAL_TILT / np.abs(gp(xs)).max()

POT: dict[str, Callable[[Array], Array]] = {
    "cos": lambda x: np.cos(x),
    "gauss": lambda x: -A_GAUSS * g(np.mod(x + np.pi, L) - np.pi),
}


def ygrid(D: float, ny: int) -> tuple[Array, Array]:
    """Y in [0, L]: Gauss-Legendre on panels, panels graded towards y = 0 where exp(-F y / D) varies fastest."""
    edges = np.unique(np.concatenate([[0.0], np.geomspace(min(D, 0.01) / 10, L, 60)]))
    t, w = np.polynomial.legendre.leggauss(ny)
    a, b = edges[:-1, None], edges[1:, None]
    return ((b - a) / 2 * t + (a + b) / 2).ravel(), ((b - a) / 2 * w).ravel()


def v_deff(F: float, D: float, pot: str = "cos", N: int = FINE["N"], ny: int = FINE["ny"]) -> tuple[float, float]:
    """Drift and effective diffusion of a passive particle in 1D (Reimann et al.).

    Args:
        F: Tilt.
        D: Noise strength; D + D_a gives scenario 1.
        pot: Potential, "cos" or "gauss".
        N: Points of the midpoint rule in x.
        ny: Gauss-Legendre points per panel in y.

    Returns:
        The drift v and D_eff.
    """
    V = POT[pot]
    x = (np.arange(N) + 0.5) * L / N  # midpoint rule in x (periodic integrands: spectrally accurate)
    y, wy = ygrid(D, ny)
    h = L / N
    Vx = V(x)
    Ep = (Vx[:, None] - V(x[:, None] - y[None, :]) - F * y[None, :]) / D
    Em = (V(x[:, None] + y[None, :]) - Vx[:, None] - F * y[None, :]) / D
    sp, sm = Ep.max(), Em.max()  # log-scale to avoid overflow at small D
    Ip = np.exp(Ep - sp) @ wy / D  # true I+ = Ip * e^sp
    Im = np.exp(Em - sm) @ wy / D  # true I- = Im * e^sm
    Sp = Ip.sum() * h
    v = L * (-np.expm1(-F * L / D)) / Sp * np.exp(-sp)
    Deff = D * L**2 * (Ip**2 * Im).sum() * h / Sp**3 * np.exp(sm - sp)
    return v, Deff
