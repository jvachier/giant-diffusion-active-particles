"""Exact drift and effective diffusion of the 1D AOUP in a tilted periodic potential, for any tau.

They follow from the cell problem of the full generator in (x, zeta):

    dx = (b(x) + s zeta) dt + sqrt(2D) dW,   b(x) = F - V'(x),   s = sqrt(Da/tau) = v_a/sqrt(2)
    dzeta = -zeta/tau dt + sqrt(2/tau) dW_a          (zeta ~ N(0,1): the active force is s*zeta = sqrt(2Da)*eta)

    L = (b + s zeta) d/dx + D d^2/dx^2 + (1/tau)(d^2/dzeta^2 - zeta d/dzeta)

Basis: Fourier e^{ikx}, |k| <= K, times normalised Hermite functions h_n(zeta) = He_n/sqrt(n!), n <= N
(orthonormal in L^2(N(0,1))). The OU part is diagonal (-n/tau), zeta acts as a ladder matrix.
    stationary measure:  ell(f) = q . f_coeffs,   M^T q = 0,  q_(k=0,n=0) = 1
    drift:               v = ell(u),  u = b + s zeta
    corrector:           -L chi = u - v,  ell(chi) = 0
    D_eff = D + 2 D ell(d chi/dx) + ell(chi (u - v))        (carre du champ of x + chi)
Checks: s = 0 -> Reimann passive formula; V = 0 -> D + Da.
"""

import numpy as np

from settings import CRITICAL_TILT, Array, L
from settings import SIGMA as SIG


def bhat_coeffs(pot: str, F: float, K: int, A: float) -> tuple[Array, Array]:
    """Fourier coefficients of b(x) = F - V'(x) for modes -2K..2K (needed for the convolution matrix)."""
    m = np.arange(-2 * K, 2 * K + 1)
    bh = np.zeros(len(m), complex)
    bh[m == 0] += F
    if pot == "cos":  # V = cos x, -V' = sin x = (e^{ix} - e^{-ix}) / 2i
        bh[m == 1] += 1 / 2j
        bh[m == -1] -= 1 / 2j
    elif pot == "gauss":  # V = -A g(x): FFT of -V' = A g'(x)
        n = 4096
        x = np.arange(n) * L / n
        gp = sum(-(x - L * j) / SIG**2 * np.exp(-0.5 * (x - L * j) ** 2 / SIG**2) for j in range(-3, 4))
        c = np.fft.fft(A * gp) / n
        bh += np.array([c[k % n] for k in m])
    elif pot != "free":
        raise ValueError(pot)
    return m, bh


def A_gauss() -> float:
    """Amplitude A of the Gaussian wells that gives the critical tilt of config/model.toml."""
    xs = np.linspace(-np.pi, np.pi, 200001)
    gp = sum(-(xs - L * j) / SIG**2 * np.exp(-0.5 * (xs - L * j) ** 2 / SIG**2) for j in range(-3, 4))
    return float(CRITICAL_TILT / np.abs(gp).max())


_AG = A_gauss()


def solve(pot: str, F: float, D: float, s: float, tau: float, K: int, N: int) -> tuple[float, float, float]:
    """Drift and effective diffusion of the active particle in 1D, for any tau (scenario 2).

    Args:
        pot: Potential, "gauss", "cos" or "free".
        F: Size of the tilt.
        D: Thermal diffusion coefficient.
        s: Standard deviation of the active force, v_a / sqrt(2).
        tau: Persistence time tau_a.
        K: Fourier modes |k| <= K.
        N: Hermite functions n <= N.

    Returns:
        The drift v, D_eff, and the sum of their spurious imaginary parts, a measure of the round-off.
    """
    k = np.arange(-K, K + 1)
    nk = len(k)
    m, bh = bhat_coeffs(pot, F, K, _AG)
    Bx = np.zeros((nk, nk), complex)  # (b g)_k = sum_j bhat_{k-j} g_j
    for i, ki in enumerate(k):
        Bx[i] = bh[(ki - k) + 2 * K]
    Dx = np.diag(1j * k)
    n = np.arange(N + 1)
    Z = np.diag(np.sqrt(n[1:]), 1) + np.diag(np.sqrt(n[1:]), -1)  # zeta h_n = sqrt(n+1) h_{n+1} + sqrt(n) h_{n-1}
    In, Ik = np.eye(N + 1), np.eye(nk)
    U = np.kron(Bx, In) + s * np.kron(Ik, Z)  # multiplication by u = b + s zeta
    M = U @ np.kron(Dx, In) + D * np.kron(Dx @ Dx, In) - np.kron(Ik, np.diag(n / tau))
    e0 = np.zeros(nk * (N + 1), complex)
    e0[K * (N + 1)] = 1.0  # constant function
    # stationary functional: M^T q = 0, q.e0 = 1  (deflated system)
    Mt = M.T.copy()
    Mt[K * (N + 1), :] = e0  # replace one equation by the normalisation
    rhs = np.zeros_like(e0)
    rhs[K * (N + 1)] = 1.0
    q = np.linalg.solve(Mt, rhs)
    ucoef = U @ e0  # coefficients of u
    v = q @ ucoef
    r = -(ucoef - v * e0)  # M chi = -(u - v)
    Md = M - np.outer(e0, q)  # deflation: enforces q.chi = 0
    chi = np.linalg.solve(Md, r)
    Deff = D + 2 * D * (q @ (np.kron(Dx, In) @ chi)) + q @ ((U - v * np.eye(len(e0))) @ chi)
    return v.real, Deff.real, abs(v.imag) + abs(Deff.imag)
