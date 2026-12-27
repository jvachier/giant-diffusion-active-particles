"""Scenario 2 in d = 1, 2, 3: the active cell problem in (x, zeta), x in the periodic cell, zeta in R^d.

This is the general expression of the paper; in 1D it agrees with cell1d.py (tests/test_numerical.py).

    dx = (b(x) + s zeta) dt + sqrt(2D) dW,   b = F - grad V,   s = v_a / sqrt(2)  (active force s*zeta = v_a eta)
    dzeta = -zeta/tau dt + sqrt(2/tau) dW_a,  zeta ~ N(0, I_d)

Generator  L = (b + s zeta).grad_x + D Lap_x + (1/tau) sum_i (d^2/dzeta_i^2 - zeta_i d/dzeta_i).
Basis: Fourier collocation on n^d points (odd n, as celld.Cell) times normalised Hermite functions h_alpha(zeta)
(orthonormal under N(0, I)), multi-indices alpha with total degree |alpha| <= N.
    stationary functional:  ell(f) = q . f,  L^T q = 0,  q . e = 1  (e = constant function)
    drift:                  v_i = ell(u_i),  u_i = b_i + s zeta_i
    correctors:             L chi_i = -(u_i - v_i),  ell(chi_i) = 0   (bordered sparse system)
    D_ij = D delta_ij + D ell(d_i chi_j + d_j chi_i) + 1/2 ell(chi_i (u_j - v_j) + chi_j (u_i - v_i))
Sparse direct solve (scipy SuperLU).
"""

import itertools
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from numerical.solvers.celld import Cell
from settings import Array


class ActiveCell:
    """The active cell problem, solved with a sparse LU factorisation (2D). One object serves any tilt, D, s and tau."""

    def __init__(self, d: int, n: int, N: int) -> None:
        """Builds the matrices that do not depend on the parameters.

        Args:
            d: Dimension.
            n: Grid points per direction (odd).
            N: Highest total degree of the Hermite functions.
        """
        self.c = Cell(d, n)
        self.d, self.n, self.N = d, n, N
        self.alphas = [a for t in range(N + 1) for a in itertools.product(range(t + 1), repeat=d) if sum(a) == t]
        self.idx = {a: k for k, a in enumerate(self.alphas)}
        na, Nx = len(self.alphas), n**d
        self.na, self.Nx = na, Nx
        # zeta_i acting on Hermite coefficients: (zeta_i f)_beta = sqrt(beta_i) f_{beta-e_i} + sqrt(beta_i+1) f_{beta+e_i}
        self.Z: list[Any] = []
        for i in range(d):
            r, c, v = [], [], []
            for k, a in enumerate(self.alphas):
                up = tuple(a[j] + (j == i) for j in range(d))
                if up in self.idx:  # zeta h_a contains sqrt(a_i+1) h_{a+e_i}
                    r.append(self.idx[up])
                    c.append(k)
                    v.append(np.sqrt(a[i] + 1))
                if a[i] > 0:  # and sqrt(a_i) h_{a-e_i}
                    dn = tuple(a[j] - (j == i) for j in range(d))
                    r.append(self.idx[dn])
                    c.append(k)
                    v.append(np.sqrt(a[i]))
            self.Z.append(sp.csr_matrix((v, (r, c)), shape=(na, na)))
        self.deg = np.array([sum(a) for a in self.alphas], float)
        self.Dx = [sp.csr_matrix(M) for M in self.c.Dm]
        self.Lap = sp.csr_matrix(self.c.Lap)
        self.e = np.zeros(na * Nx)
        self.e[:Nx] = 1.0  # constant function (alpha = 0 block, all x)

    def solve(self, Fvec: Array, D: float, s: float, tau: float) -> tuple[Array, Array]:
        """Drift and effective diffusion tensor.

        Args:
            Fvec: Tilt vector (d).
            D: Thermal diffusion coefficient.
            s: Standard deviation of the active force, v_a / sqrt(2).
            tau: Persistence time tau_a.

        Returns:
            The drift v (d) and the tensor D_ij (d x d).
        """
        d, na, Nx = self.d, self.na, self.Nx
        b = [Fvec[i] + self.c.mgradV[i] for i in range(d)]
        Ia, Ix = sp.identity(na, format="csr"), sp.identity(Nx, format="csr")
        Lx = D * self.Lap
        for i in range(d):
            Lx = Lx + sp.diags(b[i]) @ self.Dx[i]
        M = sp.kron(Ia, Lx) - sp.kron(sp.diags(self.deg / tau), Ix)
        for i in range(d):
            M = M + s * sp.kron(self.Z[i], self.Dx[i])
        M = M.tocsr()
        e = self.e
        # stationary functional q: M^T q = 0, e.q = 1 (bordered)
        Bt = sp.bmat([[M.T, sp.csr_matrix(e[:, None])], [sp.csr_matrix(e[None, :]), None]], format="csc")
        rhs = np.zeros(na * Nx + 1)
        rhs[-1] = 1.0
        q = spl.splu(Bt).solve(rhs)[:-1]
        # u_i as vectors
        U = []
        for i in range(d):
            u = np.zeros(na * Nx)
            u[:Nx] = b[i]
            ei = self.idx[tuple(int(j == i) for j in range(d))]
            u[ei * Nx : (ei + 1) * Nx] += s
            U.append(u)
        v = np.array([q @ u for u in U])
        # correctors: [M e; q^T 0][chi; lam] = [-(u - v e); 0]
        Bc = sp.bmat([[M, sp.csr_matrix(e[:, None])], [sp.csr_matrix(q[None, :]), None]], format="csc")
        lu = spl.splu(Bc)
        chi = [lu.solve(np.concatenate([-(U[i] - v[i] * e), [0.0]]))[:-1] for i in range(d)]
        dX = [sp.kron(Ia, self.Dx[i]).tocsr() for i in range(d)]
        mult = [sp.kron(Ia, sp.diags(b[i] - v[i])) + s * sp.kron(self.Z[i], Ix) for i in range(d)]  # f -> (u_i - v_i) f
        Dt = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                Dt[i, j] = (
                    D * (i == j)
                    + D * (q @ (dX[i] @ chi[j]) + q @ (dX[j] @ chi[i]))
                    + 0.5 * (q @ (mult[j] @ chi[i]) + q @ (mult[i] @ chi[j]))
                )
        return v, Dt


class ActiveCellIter(ActiveCell):
    """Same problem, solved with preconditioned GMRES (for 3D, where the sparse direct solve is too slow).

    Nonsingular reformulations:  (M^T + e e^T) q = e   and   (M + e q^T) chi_i = -(u_i - v_i)
    (both give the constrained solutions exactly). Preconditioner: block diagonal in the Hermite index, dense LU of
    L_x - (|alpha|/tau) I for each degree |alpha| (degree 0: L_x + uniform rank-one term).
    """

    def solve(self, Fvec: Array, D: float, s: float, tau: float, rtol: float = 1e-11) -> tuple[Array, Array]:
        """As ActiveCell.solve, with GMRES.

        Args:
            Fvec: Tilt vector (d).
            D: Thermal diffusion coefficient.
            s: Standard deviation of the active force, v_a / sqrt(2).
            tau: Persistence time tau_a.
            rtol: Relative tolerance of GMRES.

        Returns:
            The drift v (d) and the tensor D_ij (d x d).
        """
        import scipy.linalg as sla

        d, na, Nx = self.d, self.na, self.Nx
        b = [Fvec[i] + self.c.mgradV[i] for i in range(d)]
        Ia, Ix = sp.identity(na, format="csr"), sp.identity(Nx, format="csr")
        Lxd = D * self.c.Lap
        for i in range(d):
            Lxd = Lxd + b[i][:, None] * self.c.Dm[i]
        Lx = sp.csr_matrix(Lxd)
        M = sp.kron(Ia, Lx) - sp.kron(sp.diags(self.deg / tau), Ix)
        for i in range(d):
            M = M + s * sp.kron(self.Z[i], self.Dx[i])
        M = M.tocsr()
        MT = M.T.tocsr()
        e = self.e
        lus = {}
        for k in range(self.N + 1):
            A = Lxd - (k / tau) * np.eye(Nx)
            if k == 0:
                A = A + np.ones((Nx, Nx)) / Nx
            lus[k] = sla.lu_factor(A)
        degs = self.deg.astype(int)

        def prec(x: Array, trans: int) -> Array:
            """Applies the block-diagonal preconditioner, or its transpose (trans = 1)."""
            y = np.empty_like(x)
            for a in range(na):
                y[a * Nx : (a + 1) * Nx] = sla.lu_solve(lus[degs[a]], x[a * Nx : (a + 1) * Nx], trans=trans)
            return y

        Nt = na * Nx
        PT = spl.LinearOperator((Nt, Nt), matvec=lambda x: prec(x, 1))
        P = spl.LinearOperator((Nt, Nt), matvec=lambda x: prec(x, 0))
        AT = spl.LinearOperator((Nt, Nt), matvec=lambda x: MT @ x + e * (e @ x))
        q, info = spl.gmres(AT, e, M=PT, rtol=rtol, restart=200, maxiter=50)
        assert info == 0, f"gmres q: {info}"
        U = []
        for i in range(d):
            u = np.zeros(Nt)
            u[:Nx] = b[i]
            ei = self.idx[tuple(int(j == i) for j in range(d))]
            u[ei * Nx : (ei + 1) * Nx] += s
            U.append(u)
        v = np.array([q @ u for u in U])
        A = spl.LinearOperator((Nt, Nt), matvec=lambda x: M @ x + e * (q @ x))
        chi = []
        for i in range(d):
            x, info = spl.gmres(A, -(U[i] - v[i] * e), M=P, rtol=rtol, restart=200, maxiter=50)
            assert info == 0, f"gmres chi: {info}"
            chi.append(x)
        dX = [sp.kron(Ia, self.Dx[i]).tocsr() for i in range(d)]
        mult = [sp.kron(Ia, sp.diags(b[i] - v[i])) + s * sp.kron(self.Z[i], Ix) for i in range(d)]
        Dt = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                Dt[i, j] = (
                    D * (i == j)
                    + D * (q @ (dX[i] @ chi[j]) + q @ (dX[j] @ chi[i]))
                    + 0.5 * (q @ (mult[j] @ chi[i]) + q @ (mult[i] @ chi[j]))
                )
        return v, Dt
