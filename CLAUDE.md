# CLAUDE.md

Code and data of the paper "Persistence-controlled giant diffusion of active particles": drift and effective diffusion of
an active Ornstein-Uhlenbeck particle in a tilted periodic potential (Gaussian wells, F_c = 1), in d = 1, 2, 3.

Two independent routes to the same numbers, compared in the figures:
- **Numerical** (`numerical/`, Python with uv, float64, CPU): solves the analytical expressions.
- **Simulation** (`simulation/`, C++ and Metal, float32, Apple GPU): Langevin trajectories.

`results/README.md` describes the data.

## Layout
```
config/           all parameters (TOML), read by Python (settings.py) and C++ (simulation/config.h)
numerical/        commands (run_numerical, compute_fine, tau_scan, plan_sims), solvers/, checks/
simulation/       Makefile, metal/ (kernel, engine, aoup_metal, run_sims), plans/, cpu_reference/
figures/          one script per paper figure (fig<number>_<name>.py), common/ (style, data loaders)
results/          numerical/*.npz, sims/**/*.csv, robustness/ (checks and their scripts)
tests/            physics checks and plan/data agreement
paper/            manuscript, git-ignored
```

## Hard rules
- **Parameters live in `config/`, not in the code.** Read them through `settings.py` or `Config`; no D, v_a, tau_a, dt, grid
  size or tilt list as a literal in a script. The values there are those of the paper: for another study use command line
  options and new plans. See `config/README.md`.
- **Python never builds or launches C++ or Metal.** No `subprocess`, no bindings. Python writes a plan CSV
  (`numerical/plan_sims.py`); the native `run_sims` executes it. Native code is built with `make` only.
- **Python runs through uv**: `uv run <script>`, dependencies in `pyproject.toml` with `uv.lock` committed. Never `pip`.
- **Stored results are the data of the paper, and are not in git** (`*.npz`, `*.csv`): there is no copy to restore. Never overwrite, edit or delete a file in `results/` without the user's
  OK. New runs go to new files. `run_sims` skips what exists; keep it that way.
- **Plans in `simulation/plans/` record what was run.** Do not edit an executed plan; write a new one.
- **Numbers do not change silently.** After touching the kernel or the engine, `make check` must still give identical
  digits. After touching a solver, compare with a stored curve. If numbers change, report by how much and why.
- **Resolution comes from convergence tests** (`numerical/README.md`, `config/numerical.toml`). A case without a converged
  grid is refused, not approximated.
- Every simulated value carries its standard error, and every launch records dt, T, ntraj, seed and device.

## Conventions
- Scenarios: s1 tau_a = 0.05, s2 tau_a = 1, s3 tau_a = 100; v_a = 0.45 and D = 0.1 unless stated (`config/model.toml`). D_a = v_a^2 tau_a / 2.
- Directions: `1d`; `10`, `11`; `100`, `111`. Curve keys in `.npz` files: `<dir>_<scen>_D<D>_{v,D}`.
- "Theory" in figure labels and names (`theory_line`, `theory_D01`, `th_*.npz`) means the numerical solution of the
  analytical expressions.
- Find data with `respath.rp(name)`, no absolute paths.
- Import by package name (`from numerical.solvers.cell1d import solve`), never through `sys.path`. Keep the folders
  small: extend a command or a check before adding a script.
- C++ follows the Google style: 80 columns, PascalCase functions, `kConstant`, a comment above every function and class.
  Physics symbols keep the names of the paper (F, D, V0). No long `else if` chains: use a table (`simulation/options.h`).
  Exceptions are used for errors, unlike in the Google guide.
- Python has Google docstrings on every function outside the tests (ruff checks it); `Args`/`Returns` where units or meaning
  are not obvious.
- The kernel structs in `aoup.metal` and `aoup_engine.mm` (`Consts`, `GpuPoint`) must keep the same memory layout.

## Commands (from the repository root)
- Environment: `uv sync`
- Native build: `make build`
- Figures: `make figures`
- Everything: `make check` (lint, tests, native lint, one simulation recomputed)
- Types: `uv run mypy` (strict; `Array` from `settings.py` for numpy arrays)
- Native code: `make lint-native` (clang-format, cpplint, warnings as errors, clang-tidy), `make sanitize` after a change in memory
  handling
- Tests: `uv run pytest -q`
- Lint/format: `make lint`, `make format` (Python and C++)
- A test that reads data needs `@pytest.mark.data(...)`, so that it is skipped in a clone without data

Work is done only when `make check` passes.

## Rules (always loaded, `.claude/rules/`)
- `git.md`: never commit, push or tag unless the user explicitly asks in that message.
- `token-saving.md`: search before reading, trim output, background long runs, short replies.

## Skills (`.claude/skills/<name>/SKILL.md`)
- `run-numerical`: compute new curves and check their convergence.
- `run-simulations`: plan, estimate, run and check a simulation campaign.
- `make-figures`: regenerate or add a paper figure.
