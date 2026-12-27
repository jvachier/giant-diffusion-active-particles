"""Data loaders shared by the figure scripts: simulation CSVs (results/sims) and numerical curves (results/numerical).

D = 0.1 curves of Figs. 3-5 come from the fine-grid files computed for the paper (fine_*.npz); new curves come from
numerical/run_numerical.py (keys <dir>_<scen>_D<D>_{v,D}).
"""

from pathlib import Path

import numpy as np

from respath import rp
from settings import FIGURES, TAU, UNIT, Array

Curve = tuple[Array, Array, Array]  # F, v[F, d], D[F, d, d]

GEOKEY = {"10": "2d_10", "11": "2d_11", "100": "3d_100", "111": "3d_111"}


def load_csv(name: str) -> dict[str, Array]:
    """Columns of a simulation CSV by name; numbers as float arrays, the rest as strings."""
    lines = [l for l in open(rp(name)) if not l.startswith("#")]
    h = lines[0].strip().split(",")
    rows = [l.strip().split(",") for l in lines[1:]]
    out = {}
    for j, k in enumerate(h):
        col = [r[j] for r in rows]
        try:
            out[k] = np.array([float(x) for x in col])
        except ValueError:
            out[k] = np.array(col)
    return out


def tensor(t: dict[str, Array], i: int, d: int, err: bool = False) -> Array:
    """D tensor (d x d) of row i of a loaded CSV, or its standard errors (err)."""
    ax = "xyz"
    M = np.zeros((d, d))
    for a in range(d):
        for b in range(a, d):
            M[a, b] = M[b, a] = t[f"D{ax[a]}{ax[b]}" + ("_err" if err else "")][i]
    return M


def par_perp(Dt: Array, n: Array, E: Array | None = None) -> tuple[float, ...]:
    """D_par = n.D.n and D_perp = (tr D - D_par) / (d - 1).

    Args:
        Dt: D tensor.
        n: Unit vector of the tilt.
        E: Standard errors of the components of D.

    Returns:
        D_par and D_perp (nan in 1D), followed by their errors if E is given.
    """
    d = len(n)
    p = n @ Dt @ n
    q = (np.trace(Dt) - p) / (d - 1) if d > 1 else np.nan
    if E is None:
        return p, q

    # Linear propagation over the independent components D_ab (a <= b), each with its own standard error.
    # D_par = sum_ab n_a n_b D_ab and D_perp = sum_ab (delta_ab - n_a n_b) D_ab / (d - 1): an off-diagonal
    # component enters twice (ab and ba). Covariances between components are not stored and are neglected.
    def err(W: Array) -> float:
        """Error of sum_ab W_ab D_ab."""
        return np.sqrt(
            sum(((W[a, b] if a == b else 2 * W[a, b]) * E[a, b]) ** 2 for a in range(d) for b in range(a, d))
        )

    pe = err(np.outer(n, n))
    qe = err((np.eye(d) - np.outer(n, n)) / (d - 1)) if d > 1 else np.nan
    return p, q, pe, qe


def sim_points(t: dict[str, Array], idx: Array, dk: str) -> dict[str, Array]:
    """Arrays F, D_par, D_perp, |v| and their errors for rows idx of a loaded CSV."""
    n = UNIT[dk]
    d = len(n)
    S = np.array([par_perp(tensor(t, i, d), n, tensor(t, i, d, True)) for i in idx]).reshape(-1, 4)
    vv = np.sqrt(sum(t[f"v{a}"][idx] ** 2 for a in "xyz"[:d]))
    ve = np.sqrt(sum((t[f"v{a}_err"][idx] * t[f"v{a}"][idx] / np.maximum(vv, 1e-12)) ** 2 for a in "xyz"[:d]))
    return dict(F=t["Fmag"][idx], par=S[:, 0], epar=S[:, 2], perp=S[:, 1], eperp=S[:, 3], v=vv, ev=ve)


# ---------------- D = 0.1 data of Figs. 3-5 ----------------
def theory_D01(dk: str, scen: str) -> Curve:
    """(F, v[F, d], D[F, d, d]) at D = 0.1 from the paper's fine-grid files."""
    if dk == "1d":
        f = np.load(rp("fine_1d.npz"))
        a = f[f"{scen}_{TAU[scen]:g}"]
        return f["F"], a[:, :1], a[:, 1].reshape(-1, 1, 1)
    key = GEOKEY[dk]
    if scen == "s2":
        f = np.load(rp(f"fine_s2_{key}.npz"))
        return _with_exact(f["F"], f["v"], f["D"], key, scen) if key.startswith("3d") else (f["F"], f["v"], f["D"])
    if key.startswith("2d"):
        f = np.load(rp("fine_2d.npz"))
        return f["F"], f[f"{key}_{scen}_v"], f[f"{key}_{scen}_D"]
    if scen == "s1":
        # 3D scenario 1 is not converged below F = 0.5 (n = 17, 19, 21 disagree; D_par < 0 at F <= 0.3):
        # the curve is shown only for F >= 0.5 (robustness review, 2026-12-24).
        # At F = 0.5 and 0.55, n = 17 is not converged; there the n = 21 values are used (n = 19 and 21 agree
        # to two to three digits; results/robustness/round36_3d.py -> results/numerical/s1_3d_lowF_n21.npz).
        f = np.load(rp("fine_3d_s1.npz"))
        k = f["F"] >= 0.5 - 1e-9
        F, V, M = f["F"][k], f[f"{key}_s1_v"][k].copy(), f[f"{key}_s1_D"][k].copy()
        g = np.load(rp("s1_3d_lowF_n21.npz"))
        for j, Fj in enumerate(g[f"{key}_s1_F"]):
            i = np.where(np.isclose(F, Fj))[0][0]
            V[i] = g[f"{key}_s1_v"][j]
            M[i] = g[f"{key}_s1_D"][j]
        return F, V, M
    f = np.load(rp(f"fine_3d_s3_{key}.npz"))
    return _with_exact(f["F"], f["v"], f["D"], key, scen)


def _with_exact(F: Array, V: Array, M: Array, key: str, scen: str) -> Curve:
    """Adds the 3D points computed at the exact simulated tilts.

    They use the same grids (results/numerical/exact_3d.npz),
    so that no comparison with the simulations relies on interpolation between curve points.
    """
    try:
        e = np.load(rp("exact_3d.npz"))
    except (FileNotFoundError, OSError):
        return F, V, M
    if f"{key}_{scen}_F" not in e:
        return F, V, M
    Fe = e[f"{key}_{scen}_F"]
    keep = ~np.isin(np.round(F, 9), np.round(Fe, 9))
    F2 = np.concatenate([F[keep], Fe])
    o = np.argsort(F2)
    return F2[o], np.concatenate([V[keep], e[f"{key}_{scen}_v"]])[o], np.concatenate([M[keep], e[f"{key}_{scen}_D"]])[o]


def sims_D01(dk: str, scen: str) -> dict[str, Array]:
    """Simulated D_par, D_perp and drift at D = 0.1 (see sim_points)."""
    tau = TAU[scen]
    if dk == "1d":
        t = load_csv("scen_1d_gauss.csv")
        return sim_points(t, np.where(np.isclose(t["tau"], tau))[0], dk)
    key = GEOKEY[dk]
    if scen != "s3":
        t = load_csv(f"gauss_{key}.csv")
        if scen == "s2" and key.startswith("3d"):  # F = 0.25, 0.5 re-run at T = 20,000
            L = load_csv(f"s2long_{key}.csv")
            for j in range(len(L["Fmag"])):
                i = np.where(np.isclose(t["Fmag"], L["Fmag"][j]) & np.isclose(t["tau"], tau))[0][0]
                for k in L:
                    t[k][i] = L[k][j]
        m = np.isclose(t["tau"], tau)
    else:
        t = load_csv({"10": "sc_2d", "11": "sc_2d", "100": "sc_3d100", "111": "sc_3d111"}[dk] + f"_tau{tau:g}.csv")
        m = np.isclose(t["tau"], tau)
        if dk in ("10", "11"):
            m &= np.isclose(t["ph"], 0 if dk == "10" else np.pi / 4, atol=1e-3)
    return sim_points(t, np.where(m)[0], dk)


# ---------------- tau_a scan of Fig. 6 ----------------
def load_tau_run(fn: str | Path) -> tuple[Array, Array, Array]:
    """F, D_eff and its error from one CSV of results/sims/tau_scan_1d."""
    a = np.genfromtxt(fn, delimiter=",", names=True, skip_header=1)
    return a["Fmag"], a["Dxx"], a["Dxx_err"]


def fit_peak(F: Array, y: Array, e: Array, rng: np.random.Generator) -> tuple[Array, Array]:
    """(F*, peak) and their errors: weighted parabola through the highest points.

    The errors come from resampling the points within their errors (config/figures.toml, [peak_fit]).
    """
    p = FIGURES["peak_fit"]
    i = np.argsort(y)[-p["points"] :]
    out = []
    for k in range(p["resamplings"] + 1):
        yy = y[i] + (rng.normal(0, e[i]) if k else 0)
        c = np.polyfit(F[i], yy, 2, w=1 / e[i])
        Fs = -c[1] / (2 * c[0]) if c[0] < 0 else F[i][np.argmax(yy)]
        Fs = np.clip(Fs, F[i].min(), F[i].max())
        out.append((Fs, np.polyval(c, Fs)))
    draws = np.array(out)
    return draws[0], draws[1:].std(0)
