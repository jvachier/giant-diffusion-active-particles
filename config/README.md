# config/

All parameters of the code. Every program reads them when it starts; nothing has to be rebuilt.

| file | content | read by |
|---|---|---|
| `model.toml` | potential, D, v_a, tau_a of the scenarios | everything |
| `simulation.toml` | time step, trajectories, blocks, reruns, rules for writing plans | native programs, `plan_sims.py` |
| `launch_example.toml` | one simulation described by a file; copy it for your own runs | `aoup_metal --config` (`aoup_nd` too, without lists) |
| `numerical.toml` | resolutions, tilt grids, workers | `numerical/` |
| `checks.toml` | parameter sets of the verification scripts | `numerical/checks/` |
| `figures.toml` | what the figure scripts compute themselves | `figures/` |

Python gets them from `settings.py` (`from settings import D, VA, TAU, NUMERICAL`), C++ from `simulation/config.h`.

Precedence: command line option, then the launch file (`--config`), then the simulation plan (`dt`, `T`, `ntraj`, `seed`, `tau`, `D`, `va`, `V0`), then these
files. A plan is a complete record of a run except for `[engine]`, `discard_fraction` and the well width, which are taken
from here and written to the output when they differ from the paper.

**The values here are those of the paper.** For another study prefer command line options and new plans. If you change a
file, the stored results no longer correspond to it: write to new files, and expect `make test` to report it.

Not here on purpose: the geometry (period 2 pi, tilt directions), tolerances that belong to an algorithm, plot styles, and
the one-off scripts of `results/robustness/`, whose parameters are part of the record of what was checked.
