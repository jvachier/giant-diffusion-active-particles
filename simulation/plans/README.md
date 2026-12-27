# Simulation plans

A plan is a CSV with one GPU launch per line. `run_sims` executes it from the repository root:

    simulation/build/run_sims simulation/plans/D001.csv --dry     # what is left to do, with the GPU time
    simulation/build/run_sims simulation/plans/D001.csv

| column | meaning |
|---|---|
| `mode` | `file`: the launch has its own CSV, skipped if it exists; `table`: rows are appended to a shared CSV, skipped if present |
| `out` | output CSV, relative to the repository root (one table per dimension) |
| `dir` | tilt direction: `1d`; `10`, `11` (2D); `100`, `111` (3D) |
| `scen` | label written to tables (`passive`, `s1`, `s2`, `s3`; `-` if none); it does not set `tau` |
| `tau`, `D`, `va`, `V0` | persistence time, thermal diffusion coefficient, active speed, critical tilt of the 1D potential |
| `F` | tilts, separated by spaces; all of them run in the same launch |
| `T`, `dt`, `ntraj`, `seed` | run length (the first half is discarded), time step, trajectories per tilt, seed |

Lines starting with `#` are comments. The potential is always the Gaussian-well lattice.

The random numbers depend on the seed and on the position of a tilt in the launch, so the same line gives the same
digits (Apple M2) only if `F` is kept as it is. The plans here are the ones behind the stored results: running them again
finds everything done. To recompute, write a plan with another `out`. New plans are written by hand or by
`uv run numerical/plan_sims.py`.
