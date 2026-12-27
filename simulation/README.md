# simulation/

Native Langevin simulations. No Python is involved in building or running them.

- `metal/`: kernel, engine and the two programs `aoup_metal` (one parameter grid) and `run_sims` (a plan of launches).
- `plans/`: the plans, i.e. the record of every campaign (`plans/README.md`).
- `cpu_reference/`: the float64 C++/OpenMP reference code `aoup_nd.cpp` used to validate the GPU code.
- `config.h`, `options.h`: parameters from `config/`, and the option table shared by all programs.
- `Makefile`: `make` (Metal programs), `make cpu` (CPU reference), `make check` (recompute a stored result and compare).

Defaults (dt, T, ntraj, seed, D, well width, blocks) come from `../config/model.toml` and `../config/simulation.toml`,
read at start by `config.h`.
A single simulation is best described by a file: copy `../config/launch_example.toml` and run
`simulation/build/aoup_metal --config FILE`. Its keys are the options of `aoup_metal --help`. The active force is off unless `--va` or `--Da` is given. Command line options and plan columns take precedence.

Output CSV columns: those of aoup_metal (d, pot, Fmag, th, ph, D, Da, tau, va, v_i, v_i_err, D_ij, D_ij_err), preceded by
scen, dir, T in the shared tables. Errors are standard errors over 10 blocks of trajectories; the first half of each run
is discarded (`blocks`, `discard_fraction`).
