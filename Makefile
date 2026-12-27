# Run from the repository root.
.PHONY: setup build check test lint lint-native format sanitize check-sims figures clean
FIGURES := $(patsubst figures/%.py,%,$(wildcard figures/fig*.py))
.PHONY: $(FIGURES)

setup:
	uv sync

build:
	$(MAKE) -C simulation

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

# clang-format, warnings as errors, clang-tidy (macOS)
lint-native:
	$(MAKE) -j4 -C simulation lint

format:
	uv run ruff check --fix .
	uv run ruff format .
	$(MAKE) -C simulation format

sanitize:
	$(MAKE) -C simulation sanitize

check-sims:
	$(MAKE) -C simulation check

# all paper figures; in parallel with make -j4 figures
figures: $(FIGURES)
$(FIGURES):
	uv run figures/$@.py

check: lint lint-native test check-sims

clean:
	$(MAKE) -C simulation clean
