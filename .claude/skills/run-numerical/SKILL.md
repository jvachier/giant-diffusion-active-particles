---
name: run-numerical
description: Compute drift and effective diffusion curves from the analytical expressions (passive, scenarios 1, 2, 3 in 1D, 2D, 3D) with uv, and check their convergence. Use when asked for new curves, another D, tau_a, tilt grid or direction, or a peak position.
---

# Run the numerical solvers

## 1. Choose the driver
- Curves over the tilt at given D: `numerical/run_numerical.py`. Peak over the tilt for each D: the same with `--peak`.
- Peak against tau_a in 1D: `numerical/tau_scan.py`; extra tau_a values: `--add`.
- The D = 0.1 curves of Figs. 3-5: `numerical/compute_fine.py`.

`tau_scan.py` and `compute_fine.py` write to the files used by the paper: ask before running them.

## 2. Check the resolution
Read the table in `numerical/README.md`. The grids are in `config/numerical.toml`; `run_numerical.grid` applies them and refuses cases without a converged one
(3D with D + D_a < 0.09). Do not bypass a refusal with `--grid` except for an exploratory run, and label it as such.

## 3. Run
```bash
uv run numerical/run_numerical.py --dim 1 --scen s1,s2 --D 0.05 --F 0:3:61 --out th_<new_name>.npz
```
- Use a new `--out` name: the drivers refuse to overwrite a file, because the data is not in git.
- Points are cached in `results/numerical/cache/`, so an interrupted run resumes.
- 2D scenario 2 at D < 0.05 needs about 4 GB per worker. Run long jobs in the background.

## 4. Check
- Repeat two or three points, including the peak, on a finer grid (`--grid n=..,N=..`) and report the relative change.
- 1D: scenario 1 must approach the general expression at small tau_a.
- A new kind of check goes into `numerical/checks/`, not into a new script next to the drivers.
- D_par must be positive everywhere; a negative value means that the grid is too coarse.

## Report to the user
File written, peak D_par and F* per curve, the convergence check, and any case that was refused.
