"""Passive cell problem in d = 1, 2, 3 for the Gaussian-well lattice (square / simple cubic, period 2 pi).

    dX = b(X) dt + sqrt(2 D) dW,   b = F - grad V,   V = -A prod_i g(x_i)   (A from F_c = 1, as in aoup.metal)

Fourier collocation on an n^d grid. The generator L = b.grad + D Laplacian becomes a dense matrix.
    stationary weights w:  L^T w = 0, sum w = 1   (ell(f) = sum_j w_j f_j)
    drift:                 v = ell(b)
    correctors:            L chi_i = -(b_i - v_i),  ell(chi_i) = 0   (deflated solve)
    D_ij = D delta_ij + D ell(d_i chi_j + d_j chi_i) + (1/2) ell(chi_i (b_j - v_j) + chi_j (b_i - v_i))
Scenario 1 (tau << tau_lambda): use D + Da. Scenario 3 (adiabatic): see scenario3_nd().
"""

import itertools
from typing import Any

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from settings import CRITICAL_TILT, Array, L
from settings import SIGMA as SIG


def _g(x: Array) -> Array:
    """Periodic sum of Gaussians g(x)."""
    return sum((np.exp(-0.5 * (x - L * j) ** 2 / SIG**2) for j in range(-3, 4)), np.zeros_like(x))


def _gp(x: Array) -> Array:
    """Derivative of g."""
    return sum(
        (-(x - L * j) / SIG**2 * np.exp(-0.5 * (x - L * j) ** 2 / SIG**2) for j in range(-3, 4)), np.zeros_like(x)
    )


xs = np.linspace(-np.pi, np.pi, 200001)
A_GAUSS = CRITICAL_TILT / np.abs(_gp(xs)).max()


def diffmat(n: int) -> Array:
    """Fourier spectral first-derivative matrix on n equispaced points of [0, 2 pi).

    n must be ODD: for even n the
    Nyquist mode is annihilated by D1 and the generator gets a spurious second null vector.
    """
    assert n % 2 == 1, "use odd n"
    h = L / n
    D1 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                D1[i, j] = 0.5 * (-1) ** (i - j) / np.sin((i - j) * h / 2)
    return D1


class Cell:
    """The passive cell problem on an n^d grid, with dense matrices. One object serves any tilt and D."""

    Dm: list[Any]  # derivative along each axis: arrays here, sparse matrices in SparseCell
    Lap: Any
    mgradV: list[Array]

    def __init__(self, d: int, n: int) -> None:
        """Builds the derivative matrices and the force for n points (odd) in each of the d directions."""
        self.d, self.n = d, n
        x = np.arange(n) * L / n
        grids = np.meshgrid(*([x] * d), indexing="ij")
        self.X = [gr.ravel() for gr in grids]
        D1 = diffmat(n)
        I = np.eye(n)
        self.Dm = []
        for i in range(d):
            mats = [D1 if j == i else I for j in range(d)]
            M = mats[0]
            for m in mats[1:]:
                M = np.kron(M, m)
            self.Dm.append(M)
        self.Lap = sum(M @ M for M in self.Dm)
        g = [_g(x_) for x_ in self.X]
        gp = [_gp(x_) for x_ in self.X]
        # -grad V = A grad prod g:  component i = A g'(x_i) prod_{j != i} g(x_j)
        self.mgradV = []
        for i in range(d):
            c = A_GAUSS * gp[i]
            for j in range(d):
                if j != i:
                    c = c * g[j]
            self.mgradV.append(c)

    def solve(self, Fvec: Array, D: float) -> tuple[Array, Array]:
        """Drift and effective diffusion tensor.

        Args:
            Fvec: Tilt vector (d).
            D: Thermal diffusion coefficient; D + D_a gives scenario 1.

        Returns:
            The drift v (d) and the tensor D_ij (d x d).
        """
        d, N = self.d, self.n**self.d
        b = [Fvec[i] + self.mgradV[i] for i in range(d)]
        Lm = D * self.Lap
        for i in range(d):
            Lm += b[i][:, None] * self.Dm[i]
        one = np.ones(N)
        Lt = Lm.T.copy()
        Lt[0, :] = one
        rhs = np.zeros(N)
        rhs[0] = 1.0
        w = np.linalg.solve(Lt, rhs)
        v = np.array([w @ bi for bi in b])
        Ld = Lm - np.outer(one, w)
        R = np.column_stack([-(b[i] - v[i]) for i in range(d)])
        chi = np.linalg.solve(Ld, R)
        Dt = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                Dt[i, j] = (
                    D * (i == j)
                    + D * (w @ (self.Dm[i] @ chi[:, j]) + w @ (self.Dm[j] @ chi[:, i]))
                    + 0.5 * (w @ (chi[:, i] * (b[j] - v[j])) + w @ (chi[:, j] * (b[i] - v[i])))
                )
        return v, Dt


def scenario3_nd(cell: Cell, Fvec: Array, D: float, s: float, nodes: int) -> tuple[Array, Array, Array]:
    """Scenario 3, the adiabatic limit, from the passive cell problem.

    Average of the passive (thermal D) drift and tensor over the Gaussian tilt s*xi (xi ~ N(0, I_d)),
    plus the switching term tau * S with S = sum_{|n|>=1} <v h_n><v h_n>^T / |n|. Returns (v, <D_p>, S).
    """
    d = cell.d
    x, wq = hermegauss(nodes)
    wq = wq / np.sqrt(2 * np.pi)
    nmax = nodes - 1
    H = np.zeros((nmax + 1, nodes))
    H[0] = 1
    H[1] = x
    for k in range(1, nmax):
        H[k + 1] = (x * H[k] - np.sqrt(k) * H[k - 1]) / np.sqrt(k + 1)
    pts = list(itertools.product(range(nodes), repeat=d))
    V = np.zeros((len(pts), d))
    Dp = np.zeros((d, d))
    W = np.zeros(len(pts))
    for a, p in enumerate(pts):
        xi = np.array([x[i] for i in p])
        W[a] = np.prod([wq[i] for i in p])
        v, Dt = cell.solve(np.asarray(Fvec) + s * xi, D)
        V[a] = v
        Dp += W[a] * Dt
    vbar = W @ V
    S = np.zeros((d, d))
    for nidx in itertools.product(range(nmax + 1), repeat=d):
        tot = sum(nidx)
        if tot == 0 or tot > nmax:
            continue
        hn = np.array([np.prod([H[nidx[k], p[k]] for k in range(d)]) for p in pts])
        c = (W * hn) @ V
        S += np.outer(c, c) / tot
    return vbar, Dp, S


class SparseCell(Cell):
    """The problem of Cell with sparse matrices.

    The generator is assembled as a sparse matrix (each Fourier differentiation matrix acts
    along one axis only, so a row has ~d*n nonzeros) and solved by sparse LU (bordered systems for the
    normalisation and the zero-mean constraint). Needed in 3D at small D, where n > 17 and dense algebra is too big.
    """

    def __init__(self, d: int, n: int) -> None:
        """Builds the sparse derivative matrices and the force for n points (odd) in each of the d directions."""
        import scipy.sparse as sp

        self.d, self.n = d, n
        x = np.arange(n) * L / n
        grids = np.meshgrid(*([x] * d), indexing="ij")
        self.X = [gr.ravel() for gr in grids]
        D1 = sp.csr_matrix(diffmat(n))
        I = sp.identity(n, format="csr")
        self.Dm = []
        for i in range(d):
            M = D1 if i == 0 else I
            for j in range(1, d):
                M = sp.kron(M, D1 if j == i else I, format="csr")
            self.Dm.append(M)
        D2 = sp.csr_matrix(diffmat(n) @ diffmat(n))
        self.Lap = None
        for i in range(d):
            M = D2 if i == 0 else I
            for j in range(1, d):
                M = sp.kron(M, D2 if j == i else I, format="csr")
            self.Lap = M if self.Lap is None else self.Lap + M
        g = [_g(x_) for x_ in self.X]
        gp = [_gp(x_) for x_ in self.X]
        self.mgradV = []
        for i in range(d):
            c = A_GAUSS * gp[i]
            for j in range(d):
                if j != i:
                    c = c * g[j]
            self.mgradV.append(c)

    def solve(self, Fvec: Array, D: float) -> tuple[Array, Array]:
        """Drift and effective diffusion tensor.

        Args:
            Fvec: Tilt vector (d).
            D: Thermal diffusion coefficient; D + D_a gives scenario 1.

        Returns:
            The drift v (d) and the tensor D_ij (d x d).
        """
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl

        d, N = self.d, self.n**self.d
        b = [Fvec[i] + self.mgradV[i] for i in range(d)]
        Lm = D * self.Lap
        for i in range(d):
            Lm = Lm + sp.diags(b[i]) @ self.Dm[i]
        one = np.ones(N)
        Bt = sp.bmat([[Lm.T, sp.csr_matrix(one[:, None])], [sp.csr_matrix(one[None, :]), None]], format="csc")
        rhs = np.zeros(N + 1)
        rhs[-1] = 1.0
        w = spl.splu(Bt).solve(rhs)[:-1]
        v = np.array([w @ bi for bi in b])
        Bc = sp.bmat([[Lm, sp.csr_matrix(one[:, None])], [sp.csr_matrix(w[None, :]), None]], format="csc")
        lu = spl.splu(Bc)
        chi = np.column_stack([lu.solve(np.concatenate([-(b[i] - v[i]), [0.0]]))[:-1] for i in range(d)])
        Dt = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                Dt[i, j] = (
                    D * (i == j)
                    + D * (w @ (self.Dm[i] @ chi[:, j]) + w @ (self.Dm[j] @ chi[:, i]))
                    + 0.5 * (w @ (chi[:, i] * (b[j] - v[j])) + w @ (chi[:, j] * (b[i] - v[i])))
                )
        return v, Dt
