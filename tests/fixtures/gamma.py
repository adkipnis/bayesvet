"""gamma.py stores bayesplot 1.16.0's γ, the pointwise level of its simultaneous ECDF bands,
which correctness.simultaneous_bands must come near.
bayesplot finds γ for one ECDF by optimization, exact on its grid j/K for j < K.

It runs once, from the repository root, with R and bayesplot 1.16.0 installed:
    uv run python tests/fixtures/gamma.py
"""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import numpy as np

# the counts of ranks, the draws behind each rank and the levels of the bands
COUNTS = [50, 1000]
DRAWS = [99, 999, 1999]
LEVELS = [0.95, 0.99]

# bayesplot's γ for one ECDF of N ranks on the grid j/K, by its default optimization
SNIPPET = """
arguments <- as.numeric(commandArgs(trailingOnly = TRUE))
stopifnot(packageVersion("bayesplot") == "1.16.0")
gamma <- bayesplot:::adjust_gamma(N = arguments[1], K = arguments[2], prob = arguments[3])
cat(format(gamma, digits = 17))
"""


def compute_gamma(count: int, s: int, level: float) -> float:
    """bayesplot's γ on ppc_pit_ecdf's K = min(s + 1, 1000) intervals,
    whose inner points are the grid of simultaneous_bands for these s.
    """
    intervals = min(s + 1, 1000)
    command = ['Rscript', '-e', SNIPPET, str(count), str(intervals), str(level)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return float(result.stdout)


if __name__ == '__main__':
    cases = list(itertools.product(COUNTS, DRAWS, LEVELS))
    counts, draws, levels = (np.array(column) for column in zip(*cases))
    gamma = np.array([compute_gamma(*case) for case in cases])
    np.savez(Path(__file__).with_suffix('.npz'), count=counts, s=draws, level=levels, gamma=gamma)
