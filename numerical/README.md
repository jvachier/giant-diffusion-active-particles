# numerical/

Run every script with uv from the repository root, e.g. `uv run numerical/run_numerical.py --help`.

| command | what it computes |
|---|---|
| `run_numerical.py` | curves over the tilt, or the peak over the tilt, for any scenario, direction and D (parallel, cached) |
| `compute_fine.py` | the D = 0.1 curves of Figs. 3-5 |
| `tau_scan.py` | peak against tau_a in 1D (Fig. 6) |
| `plan_sims.py` | no solver: chooses tilts and run lengths from the curves and writes a plan for the native `run_sims` |

| `solvers/` | content |
|---|---|
| `analytic_1d.py` | Reimann integrals: passive drift and D_eff in 1D (scenario 1 with D -> D + D_a) |
| `cell1d.py` | full active cell problem in 1D, Fourier (\|k\| <= K) x Hermite (n <= N): scenario 2 |
| `scenario3_1d.py` | scenario 3 in 1D: E_eta[D_p] + tau_a S, on cached passive tables (`results/numerical/passive_table_*`) |
| `celld.py` | passive cell problem in 2D/3D, Fourier collocation n^d (dense `Cell`, sparse `SparseCell`); scenario 3 average |
| `cellactive.py` | full active cell problem in 2D/3D (scenario 2): sparse LU (2D), GMRES (3D) |

| `checks/` | content |
|---|---|
| `convergence.py` | grid convergence, independent formulas, timing |
| `passive_limit.py` | general expression at v_a = 0 against Reimann et al. and finite differences |
| `critical_tilt.py` | critical tilt F_c in each direction |

## Resolution and convergence tests

The grids are set in `config/numerical.toml` and chosen per point by `run_numerical.grid`. The tests behind them:

| case | grid | check |
|---|---|---|
| 1D scenario 2 | K = 32, N = 30 | K = 32, 48, 64 and N = 40 agree to 1e-15 at D = 0.01 |
| 1D passive / s1 | Reimann, N = 500, ny = 16 | same as N = 3000, ny = 40 to 1e-14 for D = 0.01-1, F = 0-3 (15x faster) |
| 2D passive / s1 | n = 33 (n = 49 if D + D_a < 0.05) | n = 33/49/65 at D = 0.015: 0.21599/0.21611/0.21611 |
| 2D s3 | n = 33 (49 if D < 0.015), 12^2 nodes | n = 33/41/49 at D = 0.018: 21.586/21.584/21.584 |
| 2D s2 | n = 17, N = 8 (n = 25, N = 10 if D < 0.05: ~4 GB per worker, 2 workers, ~200 s per point) | D = 0.1: 4-5 digits; D = 0.01, F = 1: n = 17 vs 25 differ by 0.7 %, more at F <= 0.7 |
| 3D passive / s1 | n = 15, only D + D_a >= 0.09 | D = 0.105, [100]: n = 15/17/21 = 0.36996/0.37000/0.36997 |
| 3D s2 | n = 15 (19 for F <= 0.5), N = 4 | 0.7 % for F >= 0.5 |
| 3D s3 | n = 13, 8^3 nodes | as in the paper |
| 3D below D = 0.1 | refused | D = 0.015: n = 17/21/25 give 0.022/0.155/0.197 (sparse LU, 65 s and 280 s per point) |
