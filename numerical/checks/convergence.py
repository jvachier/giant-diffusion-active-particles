"""Convergence, cross-checks and timing of the solvers. Writes results/numerical/convergence/<part>.json.

    uv run numerical/checks/convergence.py <part>
    uv run numerical/checks/convergence.py conv_3d_highF [100|111]
    uv run numerical/checks/convergence.py highF_points <s2|s3> <F> <n> [<n> ...]

parts: eq19_vs_eq23, colloc_vs_fourier_1d, conv_2d_passive, conv_2d_s2, conv_2d_s3_nodes, conv_3d_s1, conv_3d_s2_F025,
conv_3d_highF, highF_points, timing. Parameters: config/checks.toml. An existing result is not overwritten.
"""

import json
import resource
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from numerical.solvers.analytic_1d import FAST, v_deff
from numerical.solvers.cell1d import _AG, bhat_coeffs, solve
from numerical.solvers.cellactive import ActiveCell, ActiveCellIter
from numerical.solvers.celld import Cell, scenario3_nd
from respath import RES, unused
from settings import CHECKS, TAU, UNIT, VA, S, active_diffusion
from settings import D as D0

OUT = RES / "numerical" / "convergence"
SETS = CHECKS["convergence"]  # parameters of each part
T1, T2, T3 = TAU["s1"], TAU["s2"], TAU["s3"]
DA1 = active_diffusion(T1)
U2 = {k: UNIT[k] for k in ("10", "11")}
U3 = {k: UNIT[k] for k in ("100", "111")}


def save(part: str, data: dict[str, Any]) -> None:
    """Writes the results of a part to results/numerical/convergence/<part>.json and prints them."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{part}.json").write_text(json.dumps(data, indent=1))
    print(json.dumps(data, indent=1)[:4000])


def eq19_1d(F: float, D: float, s: float, tau: float, K: int, N: int) -> tuple[float, float]:
    """Drift and D_eff from Eq. (19), the forward corrector.

    L[w chi] = w(u - <u>) - 2D d_x w, D_eff = D + <chi><u> - <chi u>.
    Same Fourier x Hermite basis as cell1d.py, but the forward operator (L^2 adjoint of the backward matrix)
    and the forward corrector: an independent route to D_eff.
    """
    k = np.arange(-K, K + 1)
    nk = len(k)
    m, bh = bhat_coeffs("gauss", F, K, _AG)
    Bx = np.array([bh[(ki - k) + 2 * K] for ki in k])
    Dx = np.diag(1j * k)
    n = np.arange(N + 1)
    Z = np.diag(np.sqrt(n[1:]), 1) + np.diag(np.sqrt(n[1:]), -1)
    In, Ik = np.eye(N + 1), np.eye(nk)
    U = np.kron(Bx, In) + s * np.kron(Ik, Z)
    M = U @ np.kron(Dx, In) + D * np.kron(Dx @ Dx, In) - np.kron(Ik, np.diag(n / tau))
    Mf = M.conj().T  # forward operator on g = w / gaussian
    i0 = K * (N + 1)
    e0 = np.zeros(nk * (N + 1), complex)
    e0[i0] = 1
    A = Mf.copy()
    A[i0, :] = e0
    rhs = np.zeros_like(e0)
    rhs[i0] = 1
    g = np.linalg.solve(A, rhs)  # stationary density, normalised
    uco = U @ e0
    v = np.vdot(uco, g)  # <u> = int u g dmu
    rhs = U @ g - v * g - 2 * D * np.kron(Dx, In) @ g  # w(u - <u>) - 2D d_x w   (as g-coefficients)
    Ad = Mf.copy()  # singular: fix the gauge by replacing one equation
    Ad[i0, :] = e0
    rhs[i0] = 0  # psi_00 = 0 (any gauge gives the same D_eff)
    psi = np.linalg.solve(Ad, rhs)  # psi = w chi / gaussian
    Deff = D - np.vdot(uco - v * e0, psi)  # <chi><u> - <chi u> = -int psi (u - <u>)
    return float(v.real), float(Deff.real)


def part_eq19() -> None:
    """Eq. (19), forward corrector, against Eq. (23), backward corrector, in 1D."""
    p, out = SETS["eq19_vs_eq23"], []
    K, N = p["K"], p["N"]
    for tau in p["tau"]:
        for F in p["F"]:
            v19, D19 = eq19_1d(F, D0, S, tau, K, N)
            v23, D23, _ = solve("gauss", F, D0, S, tau, K, N)
            out.append(dict(tau=tau, F=F, v_eq19=v19, D_eq19=D19, v_eq23=v23, D_eq23=D23, absdiff_D=abs(D19 - D23)))
    save(
        "eq19_vs_eq23",
        dict(
            note=f"1D, D={D0:g}, v_a={VA:g}; Fourier K={K} x Hermite N={N}; "
            "Eq.(19) forward corrector vs Eq.(23) backward corrector",
            rows=out,
        ),
    )


def part_colloc() -> None:
    """Collocation (cellactive) against Fourier-Galerkin (cell1d), scenario 2 in 1D."""
    p, out = SETS["colloc_vs_fourier_1d"], []
    c, f = p["collocation"], p["fourier"]
    ac = ActiveCell(1, c["n"], c["N"])
    for F in p["F"]:
        v, Dt = ac.solve(np.array([F]), D0, S, T2)
        ex = solve("gauss", F, D0, S, T2, f["K"], f["N"])
        out.append(
            dict(
                F=F,
                D_collocation=Dt[0, 0],
                D_fourier=ex[1],
                v_collocation=v[0],
                v_fourier=ex[0],
                rel_D=abs(Dt[0, 0] / ex[1] - 1),
            )
        )
    save(
        "colloc_vs_fourier_1d",
        dict(
            note=f"scenario 2, tau={T2:g}: collocation n={c['n']},N={c['N']} (cellactive) "
            f"vs Fourier-Galerkin K={f['K']},N={f['N']} (cell1d)",
            rows=out,
        ),
    )


def part_2dp() -> None:
    """Grid and Gauss-Hermite nodes for scenarios 1 and 3 in 2D."""
    p, out = SETS["conv_2d_passive"], []
    more = p["more_nodes"]
    for dk, u in U2.items():
        for F in p["F"]:
            r = dict(dir=dk, F=F)
            for n in p["n"]:
                c = Cell(2, n)
                v, D = c.solve(F * u, D0 + DA1)
                r[f"s1_n{n}"] = float(u @ D @ u)
                v, Dp, Sm = scenario3_nd(c, F * u, D0, S, p["nodes"])
                r[f"s3_n{n}"] = float(u @ (Dp + T3 * Sm) @ u)
            v, Dp, Sm = scenario3_nd(Cell(2, more["n"]), F * u, D0, S, more["nodes"])
            r[f"s3_n{more['n']}_nodes{more['nodes']}"] = float(u @ (Dp + T3 * Sm) @ u)
            out.append(r)
            print(r, flush=True)
    save(
        "conv_2d_passive",
        dict(
            note=f"2D, D={D0:g}: D_par for scenario 1 (tau={T1:g}) and 3 (tau={T3:g}), grid n and Gauss-Hermite nodes",
            rows=out,
        ),
    )


def part_2ds2() -> None:
    """Grid and Hermite degree for scenario 2 in 2D, with timings."""
    p, out = SETS["conv_2d_s2"], []
    grids = [tuple(g) for g in p["n_N"]]
    cells = {g: ActiveCell(2, *g) for g in grids}
    for dk, u in U2.items():
        for F in p["F"]:
            r = dict(dir=dk, F=F)
            for g in grids:
                t0 = time.time()
                v, D = cells[g].solve(F * u, D0, S, T2)
                r[f"n{g[0]}_N{g[1]}"] = float(u @ D @ u)
                r[f"t_n{g[0]}_N{g[1]}"] = time.time() - t0
            out.append(r)
            print(r, flush=True)
    save(
        "conv_2d_s2",
        dict(
            note=f"2D scenario 2, D={D0:g}, tau={T2:g}: D_par vs (n, N); t_* = seconds per point (solve only)", rows=out
        ),
    )


def part_3d025() -> None:
    """Grid for scenario 2 in 3D at a small tilt, the hardest point."""
    p, out = SETS["conv_3d_s2_F025"], []
    F, N = p["F"], p["N"]
    for n in p["n"]:
        t0 = time.time()
        v, D = ActiveCellIter(3, n, N).solve(F * U3["100"], D0, S, T2)
        out.append(dict(n=n, N=N, D_par=float(D[0, 0]), v=float(v[0]), seconds=time.time() - t0))
        print(out[-1], flush=True)
        save("conv_3d_s2_F025", dict(note=f"3D [100], scenario 2, D={D0:g}, tau={T2:g}, F={F:g}", rows=out))


def part_3dhigh(only: str | None = None) -> None:
    """Grid for the three scenarios in 3D at larger tilts; only: one direction."""
    p, out = SETS["conv_3d_highF"], []
    s1, s2, s3 = p["s1"], p["s2"], p["s3"]
    tag = "" if only is None else "_" + only
    for dk, u in U3.items():
        if only is not None and dk != only:
            continue
        for F in p["F"]:
            r = dict(dir=dk, F=F)
            for n in s1["n"]:
                c = Cell(3, n)
                v, D = c.solve(F * u, D0 + DA1)
                r[f"s1_n{n}"] = float(u @ D @ u)
            for n in s3["n"]:
                v, Dp, Sm = scenario3_nd(Cell(3, n), F * u, D0, S, s3["nodes"])
                r[f"s3_n{n}"] = float(u @ (Dp + T3 * Sm) @ u)
            for n in s2["n"]:
                t0 = time.time()
                v, D = ActiveCellIter(3, n, s2["N"]).solve(F * u, D0, S, T2)
                r[f"s2_n{n}_N{s2['N']}"] = float(u @ D @ u)
                r[f"t_s2_n{n}"] = time.time() - t0
            out.append(r)
            print(r, flush=True)
            save(
                "conv_3d_highF" + tag,
                dict(
                    note=f"3D, D={D0:g}: D_par vs grid for F>={min(p['F']):g} (s1 tau={T1:g}, "
                    f"s3 tau={T3:g} with {s3['nodes']}^3 nodes, s2 tau={T2:g} with N={s2['N']})",
                    rows=out,
                ),
            )


def part_timing() -> None:
    """Seconds per point of each solver."""
    p, T = SETS["timing"], {}
    F, g1, g2, g3, g4 = p["F"], p["s2_1d"], p["s1_2d"], p["s2_2d"], p["s3_2d"]
    Fu = F * U2["11"]

    def tm(name: str, f: Callable[[], object], rep: int = 3) -> None:
        """Stores the shortest of rep timings of f."""
        ts = []
        for _ in range(rep):
            t0 = time.time()
            f()
            ts.append(time.time() - t0)
        T[name] = min(ts)
        print(name, T[name], flush=True)

    tm("1d_s1_quadrature", lambda: v_deff(F, D0 + DA1, "gauss", **FAST))
    tm(f"1d_s2_K{g1['K']}_N{g1['N']}", lambda: solve("gauss", F, D0, S, T2, g1["K"], g1["N"]))
    tm(f"2d_s1_n{g2['n']}", lambda: Cell(2, g2["n"]).solve(Fu, D0 + DA1))
    tm(f"2d_s3_n{g4['n']}_nodes{g4['nodes']}", lambda: scenario3_nd(Cell(2, g4["n"]), Fu, D0, S, g4["nodes"]), 1)
    tm(f"2d_s2_n{g3['n']}_N{g3['N']}_incl_setup", lambda: ActiveCell(2, g3["n"], g3["N"]).solve(Fu, D0, S, T2), 2)
    save("timing", dict(note=f"seconds per point, single process, Apple M2 (min over repeats), F={F:g}", seconds=T))


def part_2ds3_nodes() -> None:
    """Gauss-Hermite nodes for scenario 3 in 2D."""
    p, out = SETS["conv_2d_s3_nodes"], []
    c = Cell(2, p["n"])
    for dk, u in U2.items():
        for F in p["F"]:
            r = dict(dir=dk, F=F)
            for nd in p["nodes"]:
                v, Dp, Sm = scenario3_nd(c, F * u, D0, S, nd)
                r[f"nodes{nd}"] = float(u @ (Dp + T3 * Sm) @ u)
            out.append(r)
            print(r, flush=True)
    save(
        "conv_2d_s3_nodes",
        dict(
            note=f"2D scenario 3, D={D0:g}, tau={T3:g}, n={p['n']}: D_par vs Gauss-Hermite nodes per dimension",
            rows=out,
        ),
    )


def part_3ds1() -> None:
    """Grid for scenario 1 in 3D."""
    p, out = SETS["conv_3d_s1"], []
    for dk, u in U3.items():
        for F in p["F"]:
            r = dict(dir=dk, F=F)
            for n in p["n"]:
                v, D = Cell(3, n).solve(F * u, D0 + DA1)
                r[f"n{n}"] = float(u @ D @ u)
            out.append(r)
            print(r, flush=True)
    save("conv_3d_s1", dict(note=f"3D scenario 1 (tau={T1:g}), D={D0:g}: D_par vs grid n", rows=out))


def part_highF_points(scen: str, F: float | str, *grids: int | str) -> None:
    """Single 3D points along [111], one JSON each in convergence/highF/, resumable.

    Hermite degree and
    Gauss-Hermite nodes from config/checks.toml.
    """
    F, u, g = float(F), U3["111"], SETS["highF_points"][scen]
    for n in map(int, grids):
        fn = OUT / "highF" / f"{scen}_111_F{F:g}_n{n}.json"
        if fn.exists():
            print("skip", fn)
            continue
        t0 = time.time()
        if scen == "s2":
            v, Dt = ActiveCellIter(3, n, g["N"]).solve(F * u, D0, S, T2)
        else:
            v, Dp, Sm = scenario3_nd(Cell(3, n), F * u, D0, S, g["nodes"])
            Dt = Dp + T3 * Sm
        r = dict(
            scen=scen,
            dir="111",
            F=F,
            n=n,
            D_par=float(u @ Dt @ u),
            D_perp=float((np.trace(Dt) - u @ Dt @ u) / 2),
            v_par=float(v @ u),
            seconds=time.time() - t0,
            peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
        )
        fn.parent.mkdir(parents=True, exist_ok=True)
        fn.write_text(json.dumps(r, indent=1))
        print(r, flush=True)


PARTS: dict[str, Callable[..., None]] = {
    "eq19_vs_eq23": part_eq19,
    "colloc_vs_fourier_1d": part_colloc,
    "conv_2d_passive": part_2dp,
    "conv_2d_s2": part_2ds2,
    "conv_2d_s3_nodes": part_2ds3_nodes,
    "conv_3d_s1": part_3ds1,
    "conv_3d_s2_F025": part_3d025,
    "conv_3d_highF": part_3dhigh,
    "highF_points": part_highF_points,
    "timing": part_timing,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in PARTS:
        sys.exit(__doc__)
    unused(OUT / f"{'_'.join(sys.argv[1:3])}.json")  # conv_3d_highF takes a direction
    PARTS[sys.argv[1]](*sys.argv[2:])
