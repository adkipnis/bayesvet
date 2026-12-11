"""efficiency.py holds what the efficiency studies of prediction share: their data, their timing
and their records.

Each study times a function of `bayesvet.prediction` against the wrapper it replaces, on one grid
of datasets, outcomes and draws, unweighted and weighted, and checks that both return the same
numbers. Its script appends one JSON line per measurement to a file beside it, from which the
notebook builds its tables.

contents:
---------
simulate          draws a normal mean's posterior, its outcomes and a proposal's weights
score_likelihood  gets the pointwise log-likelihood of the posterior's draws
predict           draws each outcome's predictive draws
time_call         takes the least time of repeated calls
measure_peak      measures the most memory one call allocates
measure_gap       measures the largest difference from the wrapper and checks the tolerance
Records           locks a study's setup and appends its measurements
"""

from __future__ import annotations

import json
import platform
import subprocess
import timeit
import tracemalloc
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.stats import norm

from bayesvet import utils

DIR = Path(__file__).parent
ROOT = DIR.parents[1]
SCRIPTS = f'{DIR.relative_to(ROOT)}/*.py'

# =====================================================================================
# the setup
# =====================================================================================
# the grid and the tolerance every study shares, fixed before the first run

DATASETS = 16  # the batch of MetaBeta's evaluation cache
OUTCOMES = [100, 500, 2_000]  # near the quartiles of the rows of MixedBench's suite 1.1
DRAWS = [1_000, 4_000]  # MetaBeta's default and the count MixedBench asks of a method
REPEATS = 5  # after one warm-up call, the least time counts, as Python's timeit advises
SEEDS = list(range(10))  # of the equality check, at 500 outcomes and 1,000 draws
RTOL = 1e-10
ATOL = 1e-12

SETUP = {
    'datasets': DATASETS,
    'outcomes': OUTCOMES,
    'draws': DRAWS,
    'repeats': REPEATS,
    'seeds': SEEDS,
    'rtol': RTOL,
    'atol': ATOL,
    'chunk_values': utils.CHUNK_VALUES,
}

Kind = Literal['exact', 'heavier tails', 'proposal']

# =====================================================================================
# data
# =====================================================================================


def simulate(
    outcomes: int, draws: int, kind: Kind, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Draws outcomes y_i ~ N(μ, 1) under the prior μ ~ N(0, 2²) and draws of μ's posterior.
    'heavier tails' draws the outcomes from a Student-t of 2 degrees of freedom, which the model
    does not expect. 'proposal' draws μ from N(m + sd, (0.7 sd)²) around the posterior N(m, sd²)
    and returns the importance ratios as weights, whose tail has the shape k = 1 - 0.7² = 0.51.
    """
    if kind == 'heavier tails':
        noise = rng.standard_t(2, size=(DATASETS, outcomes))  # (b, n)
    else:
        noise = rng.standard_normal((DATASETS, outcomes))  # (b, n)
    observed = 1.0 + noise  # (b, n)
    variance = 1 / (1 / 4 + outcomes)
    sd = np.sqrt(variance)
    mean = variance * observed.sum(axis=1)  # (b,)
    if kind == 'proposal':
        center, spread = mean + sd, 0.7 * sd
    else:
        center, spread = mean, sd
    mu = rng.normal(center[:, None], spread, size=(DATASETS, draws))  # (b, s)
    weights = None
    if kind == 'proposal':
        log_ratios = norm.logpdf(mu, mean[:, None], sd) - norm.logpdf(mu, center[:, None], spread)
        weights = np.exp(log_ratios - log_ratios.max(axis=1, keepdims=True))  # (b, s)
    return observed, mu, weights


def score_likelihood(observed: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return norm.logpdf(observed[:, None, :], loc=mu[:, :, None])  # (b, s, n)


def predict(mu: np.ndarray, outcomes: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal((DATASETS, mu.shape[1], outcomes))  # (b, s, n)
    return mu[:, :, None] + noise  # (b, s, n)


# =====================================================================================
# measures
# =====================================================================================


def time_call(function: Callable, *args) -> tuple[float, object]:
    """The least time in seconds of `REPEATS` calls after a warm-up, and the warm-up's result."""
    result = function(*args)
    seconds = min(timeit.repeat(partial(function, *args), number=1, repeat=REPEATS))
    return seconds, result


def measure_peak(function: Callable, *args) -> float:
    """The most memory in GB that one call allocates, its input excluded, as Python's tracemalloc
    counts numpy's arrays.
    """
    tracemalloc.start()
    function(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e9


def measure_gap(expected: np.ndarray, actual: np.ndarray) -> tuple[float, bool]:
    """The largest absolute difference over the finite values, and whether every value lies
    within the tolerance, with NaN and inf in the same places.
    """
    within = np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
    within &= np.array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)  # (b, n)
    gap = float(np.max(np.abs(actual[finite] - expected[finite])))
    return gap, bool(within)


# =====================================================================================
# records
# =====================================================================================


class Records:
    """Locks a study's setup at its first run and appends its measurements to `<study>.jsonl`.
    Each line carries the run's time, its commit and its machine. The commit is dirty if `src/`
    or the scripts differ from it.
    """

    def __init__(self, study: str, setup: dict) -> None:
        self.path = DIR / f'{study}.jsonl'
        self._lock_setup(study, setup)
        self.stamp = {
            'run': datetime.now().isoformat(timespec='seconds'),
            'commit': self._run_git('rev-parse', '--short', 'HEAD'),
            'dirty': bool(self._run_git('status', '--porcelain', '--', 'src', SCRIPTS)),
            'machine': f'{platform.platform()}, {platform.processor()}',
        }

    def append(self, line: dict) -> None:
        with self.path.open('a') as file:
            file.write(json.dumps({**self.stamp, **line}) + '\n')

    @staticmethod
    def _lock_setup(study: str, setup: dict) -> None:
        """Records the setup at the study's first run and raises on a run whose setup differs,
        since a changed setup starts a new study.
        """
        path = DIR / 'setup.json'
        setups = json.loads(path.read_text()) if path.exists() else {}
        if study in setups and setups[study] != setup:
            raise ValueError(f'the setup of {study} differs from its first run')
        setups[study] = setup
        path.write_text(json.dumps(setups, indent=2) + '\n')

    @staticmethod
    def _run_git(*arguments: str) -> str:
        completed = subprocess.run(
            ['git', *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return completed.stdout.strip()
