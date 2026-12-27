# Native Metal version (Apple GPU, no PyTorch)

- `aoup.metal`: compute kernel. One GPU thread = one trajectory; all time steps run in a loop in registers.
  Philox4x32-10 counter-based RNG keyed by (seed, trajectory, step), Box-Muller normals, float32 with
  integer lattice-cell counts plus fractional position, exact OU update. Supports d=1 (sep), 2 (tri), 3 (fcc).
- `aoup_engine.h`, `aoup_engine.mm`: the engine (Objective-C++). Compiles the kernel at run time, splits the run into
  dispatches of `block` steps (default 2000) to avoid GPU watchdog timeouts, and computes the drift, the D tensor and
  the 10-block errors in double.
- `aoup_metal.cpp`: one parameter grid in one launch (below).
- `run_sims.cpp`: executes a plan of launches, resumable (`../plans/README.md`).

Build with `make` in `simulation/`; the programs and a copy of the kernel go to `simulation/build/`.

The options of `aoup_metal` are the same as `aoup_nd.cpp`. `--F --th --ph --D --Da/--va --tau` also accept lists `a,b,c`
or ranges `start:stop:num`; a whole scan runs in one launch. `--out file` writes the CSV. The columns are those of
aoup_nd.cpp plus `va`.

    simulation/build/aoup_metal --d 3 --F 0:3:11 --th 0.9553 --ph 0.7854 --D 0.1 --va 0.45 --tau 0.05,1,10 --T 600 --ntraj 20000 --out x.csv

## Validation (2026-12-19, Apple M2)

| Check | Reference | Metal |
| --- | --- | --- |
| Free 2D, D=0.1, Da=0.2, τ=2 | Dxx = Dyy = 0.30 | 0.300(4), 0.302(6) |
| Free 3D, same | 0.30 | 0.300, 0.302, 0.293 (±0.005) |
| 2D F=1, τ=0.05 (C++ 40k traj) | vx 0.51449, Dyy 0.532(5) | 0.51468, 0.530(9) |
| 2D F=1.5, τ=10 | vx 0.79533, Dyy 0.995(12) | 0.79547, 0.994(11) |
| 3D [111] F=1.5, va=0.45, τ=0.05 (C++ 20k) | vx 0.73286, Dxx 0.0809(9) | 0.73297, 0.0821(9) |
| 3D [111] F=1.5, τ=10 | vx 0.72018, Dxx 0.807(15) | 0.72017, 0.815(8) |
| Full 2D va=0.45 scan vs the earlier GPU run (156 values) | z-scores | mean 0.02, std 1.00 |

Speed: 4 points × 40k trajectories × 120k steps (2D) take 7.3 s, against 234 s for C++/OpenMP on 8 cores (32×).
A 52-point 2D scan or a 33-point 3D scan with 20k trajectories each takes 47 s. GPU utilisation is 99%
(ioreg Device Utilization).

## Potentials (`--pot`)

- `cos` / `sep`: V = V0 Σ cos x_i (1D: the cosine potential of the 2021 paper, F_c = V0).
- `tri` (2D), `fcc` (3D): as in aoup_nd.cpp. Note that the fcc potential cos x cos y + … has exactly flat channels
  along the axes (for example V = −1 on the line y = π, z = 0), so a tilt along [100] locks particles into them.
- `gauss` (any d): Gaussian wells on the lattice 2πZ^d, V = −A Π_i g(x_i), g(x) = Σ_n exp(−(x−2πn)²/(2σ²)),
  σ = 2π/5. The lattice sum factorises exactly; three images are kept (truncation error ~e^−28). `--V0` is the
  critical tilt in 1D (and along an axis): A = V0 / max|g'| = 2.0764 for V0 = 1, barrier ≈ 1.89. No direction is
  exactly flat.

## 1D validation against the exact formula (analytic_1d.py)

Reimann et al., PRL 87, 010602 (2001): drift and D_eff from the I± integrals, with D → D + Da for the AOUP at small τ.
The quadrature (midpoint in x, graded Gauss–Legendre in y) is converged to 6 digits.

Metal, 20,000 trajectories, F = 0…1.4, T = 2000 (D = 0.1) or 4000 (D = 0.01), dt = 0.005. z = (sim − exact)/error bar:

| Case | drift: max abs z (rms) | D_eff: max abs z (rms) | max relative dev. of D_eff |
| --- | --- | --- | --- |
| cos, D = 0.1, passive | 1.9 (0.95) | 4.0 (1.5) | 6.5% at F = 1.1 (a fluctuation: rerun with another seed and dt = 0.005/0.002/0.001 gives 1–2σ, no dt trend) |
| cos, D = 0.01, passive | 2.5 (1.1) | 3.0 (1.2) | 1.0% |
| cos, D = 0.1, Da = 0.1, τ = 0.05 | 21 (10) | 1.8 (1.0) | 3.8% |
| cos, D = 0.1, Da = 0.5, τ = 0.05 | 33 (22) | 1.7 (0.9) | 2.9% |
| cos, D = 0.01, Da = 0.01, τ = 0.05 | 8.6 (3.8) | 2.0 (1.1) | 3.5% |
| cos, D = 0.01, Da = 0.05, τ = 0.05 | 25 (11) | 3.9 (1.6) | 4.3% |
| gauss, D = 0.1, passive | 2.0 (0.9) | 2.1 (1.2) | 3.9% |
| gauss, D = 0.01, passive | 3.5 (1.2) | 1.9 (0.9) | 3.2% |

Passive runs agree within statistics. In the active runs the drift is measured to about 0.05%, so the real
finite-τ correction to the white-noise limit shows up: the simulated drift is 0.3–3% below the D+Da formula.
The 2021 analytic D_eff files (not in this repository) agree with analytic_1d.py to all printed digits. The 2021 passive
simulations agree within about 2% for F ≥ 0.8; for F ≤ 0.6 they come out too large (start at x = 0, short runs).
The 2021 active analytic *drift* files (driftana_*_scenario1.dat) contain v/(D+Da), not v.

The 2021 simulation code (l0 = 0.7, L = 2π, step x += dt (l0/L) sin(x l0/L) + F dt + …) maps onto V = cos y by
y = x l0/L, s = t (l0/L)², with tilt F L/l0 and the same D.
