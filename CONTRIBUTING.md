# Contributing

This repository holds the code and data of a paper, so the bar is reproducibility: a change must not alter a published
number without saying so.

## Setup

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/). For the simulations: macOS on Apple silicon with the
Xcode command line tools.

```bash
uv sync
uv run pre-commit install
make build        # simulations only
```

## Ground rules

- **Python never builds or launches C++ or Metal.** It writes a plan (`simulation/plans/README.md`); the native
  `run_sims` executes it.
- **Parameters live in `config/`**, not in the code. They are those of the paper; for another study use command line options
  and new plans.
- **Files in `results/` and executed plans are not edited.** New runs go to new files.
- **Changes to a solver or to the kernel are compared with stored results.** Report any difference, with its size.
- **Resolution comes from convergence tests** (`numerical/README.md`). Every simulated value has a standard error.
- Extend an existing command or check before adding a script.

## Before opening a pull request

```bash
make lint
make test
make lint-native  # if C++ or Metal changed: Google style, warnings as errors, clang-tidy (macOS)
make sanitize     # if memory handling changed: address and undefined-behaviour sanitizers
make check-sims   # if anything in simulation/ changed; needs an Apple GPU
```

`make format` fixes the formatting of all languages. Python is checked by ruff and by mypy in strict mode: annotate every
function. Public functions need a Google-style
docstring. C++ follows the [Google style](https://google.github.io/styleguide/cppguide.html), checked by clang-format,
cpplint (`CPPLINT.cfg`) and clang-tidy (`.clang-tidy`), except that errors are reported with exceptions; all tool versions are pinned in `uv.lock`.

CI runs the pre-commit hooks (ruff, mypy, clang-format, cpplint), the tests that need no data, and builds the CPU reference. It does
not build or run the Metal programs, so state the result of `make lint-native` and `make check-sims` in the pull request.

The data (`*.npz`, `*.csv`) is not in git. Do not add such files to a pull request; give the command that creates them.

Report security problems as described in `SECURITY.md`.
