---
name: run-simulations
description: Plan, estimate, run and check Langevin simulations on the Apple GPU with the native run_sims and aoup_metal programs. Use when asked to simulate, rerun, extend a scan, reduce error bars or check the time step.
---

# Run simulations

Python only writes the plan. Never start `run_sims` or `aoup_metal` from a Python script.

## 1. Build
`make build`, then `make lint-native check-sims` if the kernel or the engine changed (about 10 s).

## 2. Write a plan
Format: `simulation/plans/README.md`. Use a new plan name and new output files.
- From curves: `uv run numerical/plan_sims.py curves th_<name>.npz --table sims_<name>.csv --out <name>.csv`
  (tilts around the peak and run lengths from the correlation time; `--Fgrid` for a fixed tilt grid).
- tau_a scan: `uv run numerical/plan_sims.py tau-scan --folder results/sims/<new> --out <name>.csv`.
- One launch, not a campaign: copy `config/launch_example.toml` and run `aoup_metal --config FILE --out NEW.csv`.
- By hand for a few points. Choose T >= 200 tau_a, dt = 0.005 (dt <= tau_a / 20), ntraj = 20000.
- The defaults and the rules for tilts and run lengths are in `config/simulation.toml`. Do not edit them for one campaign: use
  the options or the plan columns.

## 3. Estimate, then run
```bash
simulation/build/run_sims simulation/plans/<name>.csv --dry
simulation/build/run_sims simulation/plans/<name>.csv --rerr 0.03
```
- Tell the user the GPU time first if it is more than 30 minutes. Run anything over 2 minutes in the background.
- One run at a time: a launch fills the GPU. An interrupted plan resumes when started again.

## 4. Check
- Convergence in time: D_par at T/2 and T agree within the errors.
- Time step: repeat the most demanding point with dt / 2 and another seed.
- Compare with the numerical curve: z = (sim - numerical) / error. Most |z| < 2; look at every |z| > 3.
- Below F_c at small D, particles stay in their well: D_par near zero then means "trapped", not a measurement.

## Report to the user
Plan file, launches run, largest relative error, the z-scores, and points that need longer runs.
