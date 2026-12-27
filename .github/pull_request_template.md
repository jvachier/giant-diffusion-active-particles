## Summary

<!-- What does this PR change, and why? Link the issue if there is one. -->

## Type of change

- [ ] Numerical solvers or drivers (`numerical/`)
- [ ] Parameters (`config/`)
- [ ] Simulation code (`simulation/metal/`, `simulation/cpu_reference/`)
- [ ] New simulation plan or new results
- [ ] Figures
- [ ] Docs or tooling

## Effect on the numbers

<!-- "None", or which stored results or figures change, by how much and why. -->

## Checklist

- [ ] `make lint` and `make test` pass
- [ ] Simulation code changed: `make lint-native` and `make check-sims` pass on an Apple GPU (CI does not run them)
- [ ] Solver changed: compared with a stored curve, and convergence checked
- [ ] No existing file in `results/` or executed plan is overwritten
- [ ] No data files (`*.npz`, `*.csv`) are added; new results come with their command, and are described in `results/README.md`
