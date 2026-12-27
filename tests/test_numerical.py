"""Physics checks of the solvers against exact results and against the stored curves."""

import numpy as np
import pytest

from numerical.solvers.analytic_1d import v_deff
from numerical.solvers.cell1d import solve
from numerical.solvers.cellactive import ActiveCell, ActiveCellIter
from numerical.solvers.celld import Cell
from numerical.solvers.scenario3_1d import Passive, scen3_hermite, scen3_nested
from respath import rp
from settings import VA, S


@pytest.mark.parametrize("F", [0.5, 1.0, 1.5])
def test_passive_limit_is_reimann(F: float) -> None:
    v, D, imag = solve("gauss", F, 0.1, 0.0, 1.0, K=32, N=2)
    np.testing.assert_allclose((v, D), v_deff(F, 0.1, "gauss"), rtol=1e-8)
    assert imag < 1e-10


@pytest.mark.parametrize("tau", [0.05, 1.0, 100.0])
def test_free_particle(tau: float) -> None:
    v, D, _ = solve("free", 1.0, 0.1, S, tau, K=4, N=10)
    assert v == pytest.approx(1.0)
    assert D == pytest.approx(0.1 + VA**2 * tau / 2)


def test_grid_solver_1d_is_reimann() -> None:
    v, D = Cell(1, 33).solve(np.array([1.0]), 0.1)
    np.testing.assert_allclose((v[0], D[0, 0]), v_deff(1.0, 0.1, "gauss"), rtol=1e-6)


def test_2d_without_tilt_is_isotropic() -> None:
    v, D = Cell(2, 17).solve(np.zeros(2), 0.3)
    np.testing.assert_allclose(v, 0, atol=1e-10)
    np.testing.assert_allclose(D, D[0, 0] * np.eye(2), atol=1e-10)
    assert 0 < D[0, 0] < 0.3


@pytest.mark.data("numerical/fine_1d.npz")
@pytest.mark.parametrize("key, tau", [("s2_1", 1.0)])
def test_stored_curve_is_reproduced(key: str, tau: float) -> None:
    f = np.load(rp("fine_1d.npz"))
    i = int(np.argmin(abs(f["F"] - 1.0)))
    np.testing.assert_allclose(solve("gauss", f["F"][i], 0.1, S, tau, 32, 30)[:2], f[key][i], rtol=1e-6)


def test_active_grid_solver_is_the_fourier_solver_in_1d() -> None:
    v, D = ActiveCell(1, 41, 20).solve(np.array([1.0]), 0.1, S, 1.0)
    np.testing.assert_allclose((v[0], D[0, 0]), solve("gauss", 1.0, 0.1, S, 1.0, 32, 30)[:2], rtol=1e-4)


def test_direct_and_iterative_solvers_agree() -> None:
    F = np.array([0.7, 0.7])
    a, b = (cls(2, 9, 3).solve(F, 0.3, S, 1.0) for cls in (ActiveCell, ActiveCellIter))
    np.testing.assert_allclose(a[0], b[0], rtol=1e-7)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-7)


@pytest.mark.data("numerical/passive_table_gauss_D0.1.npz")  # built when missing, but that takes minutes
def test_scenario3_forms_agree() -> None:
    P = Passive("gauss", 0.1)
    v, _, _, switching = scen3_hermite(P, 1.0, S, 1.0)
    v_nested, _, switching_nested = scen3_nested(P, 1.0, S, 1.0)
    assert v == pytest.approx(v_nested, rel=1e-4)
    assert switching == pytest.approx(switching_nested, rel=1e-3)
