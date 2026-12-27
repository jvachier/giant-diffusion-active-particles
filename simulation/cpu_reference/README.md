# AOUP in a tilted periodic potential, d = 1, 2, 3

`aoup_nd.cpp` generalises Jeremy's 1D code (`sim_AOUP_1D_10_05_2021/Active_Case/AOUP_1D_active_long.cpp`).

## Model (dimensionless: period 2π, mobility 1, V0 = 1)

    dr/dt       = -∇V(r) + F + sqrt(2 Da) η + sqrt(2 D) ξ
    τ dη/dt     = -η + ξ_a          <η_i(t) η_j(s)> = δ_ij exp(-|t-s|/τ) / (2τ)

All noise is additive, so Itô = Stratonovich and no spurious drift is needed.
Free particle: D_eff = D + Da for every τ.

Potentials: `sep` (sum of cosines, decouples for AOUP; check only), `tri` (2D triangular lattice,
three wavevectors), `fcc` (3D, cos x cos y + cos y cos z + cos z cos x). Note that cos x cos y in 2D is
separable in rotated axes, so it is not used.

## Numerics

- Euler–Maruyama for position, exact OU update for η, uniform start in the cell, stationary η start.
- One RNG stream per trajectory (thread-safe OpenMP). The old `AOUP_1D_active_parallel.cpp` shared one
  generator and one noise variable between threads and should not be reused.
- Drift and the D_eff tensor come from the slope of mean and covariance of the displacement between
  t1 = frac·T and T, which removes the initial transient. Error bars come from 10 independent blocks.

## Build and run

    make -C simulation cpu          # needs an OpenMP compiler: brew install llvm
    simulation/build/aoup_nd --d 2 --pot tri --F 1.0 --ph 0.3 --D 0.1 --Da 0.1 --tau 1 --T 600 --dt 0.005 --ntraj 2000

Output: a comment line, then CSV header and one row with v_i, D_ij and their errors.

## Validation done (2026-12-19)

| Check | Expected | Simulation |
| --- | --- | --- |
| Free 2D, D=0.1, Da=0.2, τ=2 | D_xx = D_yy = 0.30 | 0.300 ± 0.012, 0.298 ± 0.008 |
| 1D passive, D=0.3, F=1.0 (Reimann 2001) | v = 0.529, D_eff = 0.633 | 0.531, 0.640 ± 0.021 |
| 1D passive, D=0.3, F=1.5 | v = 1.150, D_eff = 0.528 | 1.157, 0.499 ± 0.022 |
| 1D active, D=0.1, Da=0.2, τ=0.02 (expect D → D+Da) | as above | F=1: 0.528, 0.632 ± 0.015; F=1.5: 1.155, 0.511 ± 0.020 |
| 2D separable, F=1 along x, D=0.3 | x: 1D result; y: Lifson–Jackson 0.0073 | 0.530, 0.643; D_yy = 0.0070 |
