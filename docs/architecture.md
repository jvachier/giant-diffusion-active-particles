# Architecture

An active Ornstein-Uhlenbeck particle moves in a tilted periodic potential:

    dr/dt = -grad V(r) + F n + v_a eta + sqrt(2 D) xi,      tau_a deta/dt = -eta + sqrt(tau_a) xi_a

The repository computes its drift v and effective diffusion tensor D_ij in two independent ways and compares them.

## Data flow

    config/*.toml ──────────────┬──────────────────────────────┐
                                v                              v
    numerical/run_numerical.py, compute_fine.py, tau_scan.py   simulation/build/run_sims, aoup_metal
                                |                              ^            |
                                v                              |            v
                  results/numerical/*.npz ── plan_sims.py ── plans/*.csv   results/sims/**/*.csv
                                |                                           |
                                └──────────────> figures/*.py <─────────────┘

Python and the native programs exchange files only. Python never starts a simulation.

## Numerical side

| case | method | code |
|---|---|---|
| passive, scenario 1 (small tau_a) | passive problem with D + D_a; closed form in 1D, cell problem on a grid in 2D, 3D | `analytic_1d.py`, `celld.py` |
| scenario 2 (any tau_a) | cell problem in position and active noise | `cell1d.py`, `cellactive.py` |
| scenario 3 (large tau_a) | average of the passive result over the slow active tilt, plus the switching term tau_a S | `scenario3_1d.py`, `celld.scenario3_nd` |

All solvers return the drift and the D tensor (1D: two numbers). `run_numerical.point` selects the solver and
`run_numerical.grid` the resolution. Finished points are cached, so an interrupted run resumes.

## Simulation side

| file | role |
|---|---|
| `config.h` | reads the TOML files |
| `options.h` | one table of options per program: command line, launch file (`--config`) and help text |
| `metal/aoup.metal` | the kernel: one GPU thread integrates one trajectory |
| `metal/aoup_engine.{h,mm}` | grid of parameters, GPU state (`Ensemble`), statistics, CSV format |
| `metal/aoup_metal.cpp` | one launch from options or a file |
| `metal/run_sims.cpp` | many launches from a plan, resumable |
| `cpu_reference/aoup_nd.cpp` | the same physics in double precision, written separately as a check |

A launch goes through these steps:

1. `MakeGrid` combines the lists of parameters into points, each with `ntraj` trajectories.
2. `Ensemble` draws the initial state on the CPU and copies it to the GPU.
3. `Ensemble::Advance` runs the time steps in short dispatches, because the GPU watchdog stops long ones. The random numbers
   depend only on (seed, trajectory, step), so the split does not change the result.
4. The displacements are read at t1 = `discard_fraction` T and at T, in double precision.
5. `Statistics` gives v and D_ij from the growth of the mean and the covariance between t1 and T; `BlockError` gives the
   standard errors from 10 blocks of trajectories.

Positions are stored as integer cell counts plus a fraction of the unit cell, so float32 does not lose precision with the
distance travelled.

## How to extend

**A new parameter.** Add it to the file in `config/`. Python: read it through `settings.py`. C++: add a field to `RunConfig`,
read it in `DefaultConfig`, and register it in `MakeOptions`; it then works on the command line and in a launch file. If it
changes the physics, write it in `CsvMeta`, so that `run_sims` does not mistake old rows for new ones.

**A new potential.** Kernel: a new `POT` branch in `force`. Engine: its number in `PotentialId`, its unit cell if it is not
cubic, and the dimensions in `ResolvePotential`. CPU reference: a force function and a line in `FindForce`. Numerical side:
the solvers in 2D and 3D assume the Gaussian wells. Compare the GPU and the CPU reference before using it.

**A new scenario or curve.** Extend `run_numerical.point` and `grid`, with a convergence test in `numerical/checks/` and a line
in the table of `numerical/README.md`.

**After a change.** `make check` recomputes a stored simulation and must give identical digits.
