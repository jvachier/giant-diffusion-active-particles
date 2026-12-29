# Giant diffusion of active particles

Code and data for "Persistence-controlled giant diffusion of active particles": an active Ornstein-Uhlenbeck particle in
a tilted periodic potential (Gaussian-well lattice, F_c = 1, dimensionless units) in d = 1, 2, 3.

| folder | what | entry point |
|---|---|---|
| `config/` | all parameters: model, simulations, resolutions, checks, figures | `config/README.md` |
| `numerical/` | numerical solution of the analytical expressions (scenarios 1, 2, 3 and passive), Python with uv | `numerical/run_numerical.py` |
| `simulation/` | Langevin simulations, native C++/Metal on the Apple GPU | `simulation/build/run_sims` |
| `figures/` | one script per paper figure, shared style and loaders in `figures/common/` | `make figures` |
| `results/` | all data: `numerical/*.npz`, `sims/**.csv` (see `results/README.md`); not in git, created by the code | |
| `tests/` | physics checks of the solvers, agreement of the plans with the stored data | `uv run pytest` |

`docs/architecture.md` explains how the parts fit together and how to extend them. `results/README.md` describes the data.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The simulations also need macOS on Apple silicon with the Xcode command line tools.

    uv sync          # Python environment, exact versions from uv.lock
    make build       # aoup_metal and run_sims, in simulation/build/
    make lint test   # style, types and tests (tests that need the data are skipped without it)
    make check       # the same, the native lint, and one stored simulation recomputed and compared (needs the data)

The data files (`*.npz`, `*.csv`) are not in the repository. The programs below create them; the figures need them.

## Typical session

Run everything from the repository root.

    # numerical curves: parallel over (direction, scenario, D, F), resumable (cache in results/numerical/cache)
    uv run numerical/run_numerical.py --dim 1 --scen passive,s1,s2,s3 --D 0.01,0.1,1 --F 0:3:121 --out th_new.npz
    # simulations where they matter: tilts and run lengths chosen from the numerical curves, written to a plan
    uv run numerical/plan_sims.py curves th_new.npz --Fgrid 0.25:3:12 --table sims_new.csv --out new.csv
    # the native program executes the plan (resumable)
    simulation/build/run_sims simulation/plans/new.csv --dry
    simulation/build/run_sims simulation/plans/new.csv --rerr 0.03
    # one simulation described by a file
    simulation/build/aoup_metal --config config/launch_example.toml --out x.csv
    # figures
    uv run figures/fig3_5_grids.py     # or all of them: make figures

The parameters are in `config/*.toml`, read by both the Python and the native programs. Command line options and plans
override them; the values in the files are those of the paper.

Python never starts a simulation: the plan file is the only link between the two sides.

## Hardware

- Numerical results: CPU process pool (6 workers by default, 1 BLAS thread each; 3D scenarios 2 and 3 at most 2 workers; `[run]` in `config/numerical.toml`).
  The cell problems need double precision, which Apple GPUs do not have, so Metal is not used for them.
- Simulations: one Metal kernel, one GPU thread per trajectory (float32 positions with integer cell counts, Philox
  RNG); 2.6e9 trajectory-steps per second in 2D on an M2.

## Citation

If you use this code or data, please cite [arXiv:2612.45157](https://arxiv.org/abs/2612.45157):

```bibtex
@misc{vachier2026persistence,
  title         = {Persistence-controlled giant diffusion of active particles},
  author        = {Vachier, Jeremy},
  year          = {2026},
  eprint        = {2612.45157},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.soft},
  url           = {https://arxiv.org/abs/2612.45157}
}
```

## Licence

The code is released under the MIT licence, see [LICENSE](LICENSE).
