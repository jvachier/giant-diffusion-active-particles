"""Critical tilt F_c(n) of the Gaussian-well lattice: largest F at which V - F n.r keeps a minimum (1D, [10], [11], [100], [111])."""

from typing import Any

import numpy as np
from scipy.optimize import minimize

from numerical.solvers.celld import A_GAUSS as A
from numerical.solvers.celld import SIG, L, _g, _gp
from settings import CHECKS, Array


def gpp(x: Array) -> Array:
    """Second derivative of the periodic sum of Gaussians."""
    return sum(
        (((x - L * j) ** 2 / SIG**4 - 1 / SIG**2) * np.exp(-0.5 * (x - L * j) ** 2 / SIG**2) for j in range(-3, 4)),
        np.zeros_like(x),
    )


def grad(r: Array) -> Array:  # grad V, V=-A prod g
    """Gradient of V at r."""
    g = np.array([_g(x) for x in r])
    gp = np.array([_gp(x) for x in r])
    d = len(r)
    return np.array([-A * gp[i] * np.prod([g[k] for k in range(d) if k != i]) for i in range(d)])


def hess(r: Array) -> Array:
    """Hessian of V at r."""
    d = len(r)
    g = [_g(x) for x in r]
    gp = [_gp(x) for x in r]
    gpp_ = [gpp(x) for x in r]
    p: Any
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            p = 1.0
            for k in range(d):
                p *= gpp_[k] if (k == i == j) else gp[k] if (k == i or k == j) else g[k]
            H[i, j] = -A * p
    return H


def Fc(tilt: list[int], ngrid: int) -> tuple[float, float, float, float, Array]:
    """Critical tilt along a direction: the largest force along it at which the tilted potential keeps a minimum.

    Args:
        tilt: Direction, for example [1, 1].
        ngrid: Points per direction of the first scan of the well.

    Returns:
        F_c from the scan, F_c refined, the remaining force across the direction, the smallest eigenvalue of the Hessian
        there (about zero), and the position.
    """
    d = len(tilt)
    n = np.array(tilt, float)
    n /= np.linalg.norm(n)
    best = 0.0
    bestr = np.zeros(d)
    ax = np.linspace(-np.pi / 2, np.pi / 2, ngrid)  # wells at 0; minima of tilted pot lie within the well
    for r in np.array(np.meshgrid(*[ax] * d)).reshape(d, -1).T:
        G = grad(r)
        Fm = np.linalg.norm(G)
        if Fm < 1e-9:
            continue
        if np.dot(G, n) / Fm > 0.9995 and np.linalg.eigvalsh(hess(r)).min() > -1e-9 and Fm > best:
            best, bestr = float(Fm), r
    if best == 0:
        raise RuntimeError(f"no force along {tilt} on this grid: increase the number of points")
    # refine: maximize G.n s.t. perp=0 via penalty
    f = lambda r: -np.dot(grad(r), n) + 1e4 * np.sum((grad(r) - np.dot(grad(r), n) * n) ** 2)
    res = minimize(f, bestr, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
    G = grad(res.x)
    perpendicular = float(np.linalg.norm(G - np.dot(G, n) * n))
    return best, float(np.dot(G, n)), perpendicular, float(np.linalg.eigvalsh(hess(res.x)).min()), res.x


def has_min(tilt: list[int], F: float, d: int) -> bool:
    """Whether V - F n.r has a minimum, searched by descent from random starting points."""
    n = np.array(tilt, float)
    n /= np.linalg.norm(n)
    U = lambda r: -A * np.prod([_g(x) for x in r]) - F * np.dot(n, r)
    rng = np.random.default_rng(0)
    for _ in range(20):
        r0 = rng.uniform(-np.pi, np.pi, d)
        res = minimize(U, r0, jac=lambda r: grad(r) - F * n, method="BFGS", options=dict(maxiter=2000))
        if res.success and np.linalg.norm(res.x) < 10 and np.linalg.eigvalsh(hess(res.x)).min() > 0:
            return True
    return False


if __name__ == "__main__":
    p = CHECKS["critical_tilt"]
    for n, ng in p["scan"]:
        print(n, Fc(n, ng))
    print("check by descent")
    for n in p["descent"]:
        print(n, [(F, has_min(n, F, len(n))) for F in p["descent_F"]])
