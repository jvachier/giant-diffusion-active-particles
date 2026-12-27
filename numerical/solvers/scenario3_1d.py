"""Adiabatic (scenario 3, tau >> tau_lambda) drift and effective diffusion of the 1D AOUP in a tilted periodic potential.

The active force f = sqrt(2 Da) eta is a slow OU tilt: Gaussian, variance s^2 = Da/tau = v_a^2/2, correlation time tau.
On time scales << tau the particle sees a constant tilt F + f, so with xi ~ N(0,1):

    v_eff = < v_p(F + s xi) >
    D_eff = < D_p(F + s xi) >  +  tau * sum_{n>=1} <v_p He_n>^2 / (n! n)        (Hermite form)
          = < D_p >  +  tau * int dxi [ int_{-inf}^{xi} phi(u) (v_p(u) - v_eff) du ]^2 / phi(xi)   (nested form, as in the paper)

v_p, D_p: exact passive Reimann drift / D_eff at the thermal D only (analytic_1d.v_deff). phi: standard normal density.
Check: V0 = 0 gives v_p = F + s xi, D_p = D -> D_eff = D + tau s^2 = D + Da.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from numerical.solvers.analytic_1d import TABLE, v_deff
from respath import rp
from settings import NUMERICAL, POTENTIAL_TAG, Array

HERMITE = NUMERICAL["scenario3_1d"]
PassiveCurves = Callable[[Array], tuple[Array, Array]]  # tilts -> v_p, D_p


def make_interp(xg: Array, yg: Array) -> Callable[[Array], Array]:
    """Cubic (Catmull-Rom) interpolation on a uniform grid."""
    h = xg[1] - xg[0]
    n = len(xg)

    def f(x: Array) -> Array:
        x = np.asarray(x, float)
        t = np.clip((x - xg[0]) / h, 0, n - 1 - 1e-12)
        i = np.clip(t.astype(int), 1, n - 3)
        u = t - i
        y0, y1, y2, y3 = yg[i - 1], yg[i], yg[i + 1], yg[i + 2]
        return y1 + 0.5 * u * (y2 - y0 + u * (2 * y0 - 5 * y1 + 4 * y2 - y3 + u * (3 * (y1 - y2) + y3 - y0)))

    return f


def table_file(pot: str, D: float) -> Path:
    """Path of the passive table of a potential and D."""
    tag = POTENTIAL_TAG if pot == "gauss" else ""
    return rp(f"passive_table_{pot}{tag}_D{D:g}.npz")


def table_tilts() -> Array:
    """Tilt grid of the passive tables ([passive_table] in config/numerical.toml)."""
    F_max, step = NUMERICAL["passive_table"]["F_max"], NUMERICAL["passive_table"]["F_step"]
    return np.arange(0, F_max + step / 2, step)


def table(pot: str, D: float) -> tuple[Array, Array, Array]:
    """Passive drift and diffusion on the tilt grid, read from results/ or computed and stored there.

    Returns:
        The tilts, v_p and D_p.
    """
    fn = table_file(pot, D)
    if fn.exists():
        z = np.load(fn)
        return z["F"], z["v"], z["d"]
    Fg = table_tilts()
    vd = np.array([v_deff(F, D, pot, **TABLE) for F in Fg])
    np.savez(fn, F=Fg, v=vd[:, 0], d=vd[:, 1])
    return Fg, vd[:, 0], vd[:, 1]


class Passive:
    """v_p, D_p for any real tilt, using the symmetry of cos and gauss: v_p(-F) = -v_p(F), D_p(-F) = D_p(F)."""

    def __init__(self, pot: str, D: float, free: bool = False) -> None:
        """Loads or builds the table.

        Args:
            pot: Potential, "gauss" or "cos".
            D: Thermal diffusion coefficient.
            free: No potential: v_p = F and D_p = D.
        """
        self.free, self.D = free, D
        if not free:
            self.Fg, self.v, self.d = table(pot, D)
            self.iv, self.idd = make_interp(self.Fg, self.v), make_interp(self.Fg, self.d)

    def __call__(self, F: Array) -> tuple[Array, Array]:
        """v_p and D_p at the tilts F."""
        F = np.asarray(F, float)
        if self.free:
            return F, np.full_like(F, self.D)
        a = np.abs(F)
        return np.sign(F) * self.iv(a), self.idd(a)


def scen3_hermite(
    P: PassiveCurves,
    F: float,
    s: float,
    tau: float,
    nodes: int = HERMITE["nodes"],
    nmax: int = HERMITE["hermite_max"],
) -> tuple[float, float, float, float]:
    """Scenario 3 in the Hermite form (module docstring).

    Args:
        P: Passive drift and diffusion, usually a Passive object.
        F: Tilt.
        s: Standard deviation of the active force, v_a / sqrt(2).
        tau: Persistence time tau_a.
        nodes: Gauss-Hermite nodes.
        nmax: Highest Hermite function in the switching term.

    Returns:
        The drift, D_eff = <D_p> + tau S, <D_p>, and the switching term S.
    """
    x, w = hermegauss(nodes)
    w = w / np.sqrt(2 * np.pi)
    v, d = P(F + s * x)
    veff, D0 = w @ v, w @ d
    h0, h1 = np.ones_like(x), x.copy()
    S = 0.0
    hs = [h0, h1]
    for n in range(1, nmax + 1):
        c = w @ (v * hs[n])  # <v h_n>, h_n = He_n / sqrt(n!)
        S += c * c / n
        hs.append((x * hs[n] - np.sqrt(n) * hs[n - 1]) / np.sqrt(n + 1))
    return veff, D0 + tau * S, D0, S


def scen3_nested(
    P: PassiveCurves, F: float, s: float, tau: float, umax: float = 9.0, nu: int = 6001
) -> tuple[float, float, float]:
    """Scenario 3 in the nested form of the paper, on a uniform grid; a check of scen3_hermite.

    Args:
        P: Passive drift and diffusion.
        F: Tilt.
        s: Standard deviation of the active force, v_a / sqrt(2).
        tau: Persistence time tau_a.
        umax: The grid is [-umax, umax], in standard deviations.
        nu: Points of the grid.

    Returns:
        The drift, D_eff, and the switching term S.
    """
    u = np.linspace(-umax, umax, nu)
    du = u[1] - u[0]
    phi = np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
    v, d = P(F + s * u)
    veff = np.trapezoid(phi * v, u)
    g = phi * (v - veff)
    G = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2) * du])  # int_{-inf}^{u}
    integrand = np.where(phi > 1e-300, G * G / np.maximum(phi, 1e-300), 0.0)
    tz = np.trapezoid
    S = tz(integrand, u)
    return float(veff), float(tz(phi * d, u) + tau * S), float(S)
