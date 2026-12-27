"""Parameters from config/*.toml (see config/README.md), and the quantities derived from them."""

import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]  # type of every numpy array in the annotations

CONFIG = Path(__file__).resolve().parent / "config"


def load(name: str) -> dict[str, Any]:
    """The content of config/<name>.toml."""
    with open(CONFIG / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


MODEL = load("model")
NUMERICAL = load("numerical")
SIMULATION = load("simulation")
CHECKS = load("checks")
FIGURES = load("figures")

L = 2 * np.pi  # lattice period, the unit of length
CRITICAL_TILT: float = MODEL["potential"]["critical_tilt"]
SIGMA: float = L / MODEL["potential"]["period_over_sigma"]
D: float = MODEL["particle"]["D"]
VA: float = MODEL["particle"]["v_a"]
TAU: dict[str, float] = MODEL["scenarios"]  # {"s1": tau_a, "s2": ..., "s3": ...}
S = float(VA / np.sqrt(2))  # standard deviation of the active force

# Tilt directions by dimension, and the unit vector of each.
DIRS = {1: {"1d": [1]}, 2: {"10": [1, 0], "11": [1, 1]}, 3: {"100": [1, 0, 0], "111": [1, 1, 1]}}
UNIT = {k: np.array(v, float) / np.linalg.norm(v) for dirs in DIRS.values() for k, v in dirs.items()}

# Part of the names of stored tables: empty for the potential of the paper, so that another one never reuses them.
_shape = (CRITICAL_TILT, MODEL["potential"]["period_over_sigma"])
POTENTIAL_TAG = "" if _shape == (1.0, 5.0) else "_Fc{:g}_w{:g}".format(*_shape)


def active_diffusion(tau: float, va: float = VA) -> float:
    """D_a = v_a^2 tau_a / 2."""
    return 0.5 * va**2 * tau
