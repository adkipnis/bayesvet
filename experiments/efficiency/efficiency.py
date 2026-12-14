"""efficiency.py holds what the studies of computational efficiency share: the grid, the data and
the protocol.

Each study measures a function of `bayesvet` against the wrapper it replaces, on one grid of
datasets, outcomes and draws for prediction, or on one grid of parameters and draws for correctness
and agreement, unweighted and weighted, and checks that both return the same numbers. Its script
names both arms and appends one JSON line per measurement to a file beside it, from which the
notebook builds its tables.

contents:
---------
simulate                 draws a normal mean's posterior, its outcomes and a proposal's weights
build_log_likelihood     gets the pointwise log-likelihood of the posterior's draws
build_replications       draws each outcome's replications
iterate_cells            yields each cell of the grid with the arms' arguments
simulate_seed            gives one seed's arguments for the equality check
Posteriors               holds the draws of b posteriors, their reference and their ground truth
simulate_posteriors      draws the posteriors of p normal means, their reference and weights
iterate_posteriors       yields each cell of the grid of parameters with its posteriors
simulate_posterior_seed  gives one seed's posteriors for the equality check
measure_call             measures the least time, the peak memory and the result of a call
measure_gap              measures the largest difference from the wrapper and checks the tolerance
measure_loo_gaps         measures the largest differences in PSIS-LOO's ELPD and k̂
Records                  locks a study's setup and appends its measurements
measure_arms             measures and records both arms on one cell
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
import timeit
import tracemalloc
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from scipy.stats import norm

from bayesvet import prediction, utils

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

# the grid of the scores of correctness and agreement, which share the draws and the protocol
PARAMETERS = [2, 7, 198]  # the smallest, median and largest problem of MixedBench's suite 1.1
POSTERIORS = 512  # the batch of the evaluation in which PSIS-LOO was timed (ADR 0003)
REFERENCE_DRAWS = 4_000  # the suite's four chains of 1,000

POSTERIOR_SETUP = {
    'parameters': PARAMETERS,
    'posteriors': POSTERIORS,
    'reference_draws': REFERENCE_DRAWS,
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


def build_log_likelihood(
    observed: np.ndarray, mu: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    """The arrays that PSIS-LOO and the log-sum-exp read: the pointwise log-likelihood of the
    posterior's draws. It takes `rng` only to share the signature of `build_replications`.
    """
    return [norm.logpdf(observed[:, None, :], loc=mu[:, :, None])]  # [(b, s, n)]


def build_replications(
    observed: np.ndarray, mu: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    """The arrays that the CRPS and the PIT read: each outcome's replications μ_s + ε with
    ε ~ N(0, 1), and the outcomes.
    """
    noise = rng.standard_normal((DATASETS, mu.shape[1], observed.shape[1]))  # (b, s, n)
    return [mu[:, :, None] + noise, observed]  # [(b, s, n), (b, n)]


def iterate_cells(*, build: Callable) -> Iterator[tuple[dict, list]]:
    """Yields each cell's record fields and the arms' arguments, the arrays `build` returns and
    the weights, all drawn from one generator in the grid's order.
    """
    rng = np.random.default_rng(0)
    for draws in DRAWS:
        for outcomes in OUTCOMES:
            for kind in ('exact', 'proposal'):
                observed, mu, weights = simulate(outcomes, draws, kind, rng)
                arrays = build(observed, mu, rng)
                cell = {
                    'part': 'speed',
                    'draws': draws,
                    'outcomes': outcomes,
                    'weighted': weights is not None,
                    'input_gb': arrays[0].nbytes / 1e9,
                }
                yield cell, [*arrays, weights]


def simulate_seed(kind: Kind | Literal['counts'], seed: int, *, build: Callable) -> list:
    """One seed's arguments of the arms at 500 outcomes and 1,000 draws, for the equality check.
    Counts are the exact draws and outcomes rounded to integers, which tie with each other.
    """
    rng = np.random.default_rng(seed)
    simulated = 'exact' if kind == 'counts' else kind
    observed, mu, weights = simulate(500, 1_000, simulated, rng)
    arrays = build(observed, mu, rng)
    if kind == 'counts':
        arrays = [np.round(array) for array in arrays]
    return [*arrays, weights]


# =====================================================================================
# data of parameters
# =====================================================================================

PosteriorKind = Literal['exact', 'weighted', 'tied', 'absent']
POSTERIOR_KINDS = list(get_args(PosteriorKind))


@dataclass
class Posteriors:
    """The draws of b posteriors of p parameters and what the scores read beside them:
    - draws: a method's s draws of each posterior
    - reference: a reference sampler's s' draws of each posterior
    - ground truth: the parameters that simulated each dataset
    - weights: the method's importance weights, None for unweighted draws
    """

    draws: np.ndarray  # (b, s, p)
    reference: np.ndarray  # (b, s', p)
    ground_truth: np.ndarray  # (b, p)
    weights: np.ndarray | None  # (b, s)


def simulate_posteriors(
    parameters: int, draws: int, kind: PosteriorKind, rng: np.random.Generator
) -> Posteriors:
    """Draws the ground truth θ_j ~ N(0, 1) of p parameters, one observation y_j ~ N(θ_j, 1/2²)
    of each, and the method's and the reference's draws from the posterior N(0.8 y_j, 0.2).
    'weighted' adds weights w ~ LogNormal(0, 1), which keep about 37% of the draws effective at
    any p, since the moments' cost does not depend on what the weights mean.
    'tied' rounds the draws, the reference and the ground truth to integers.
    'absent' drops the last parameter from every second dataset, its draws, reference and ground
    truth NaN.
    """
    shape = (POSTERIORS, parameters)
    ground_truth = rng.standard_normal(shape)  # (b, p)
    observed = ground_truth + 0.5 * rng.standard_normal(shape)  # (b, p)
    mean = 0.8 * observed  # (b, p)
    sd = math.sqrt(0.2)
    method_draws = rng.normal(mean[:, None], sd, size=(POSTERIORS, draws, parameters))
    reference = rng.normal(mean[:, None], sd, size=(POSTERIORS, REFERENCE_DRAWS, parameters))
    weights = None
    match kind:
        case 'weighted':
            weights = rng.lognormal(0.0, 1.0, size=(POSTERIORS, draws))  # (b, s)
        case 'tied':
            method_draws = np.round(method_draws)
            reference = np.round(reference)
            ground_truth = np.round(ground_truth)
        case 'absent':
            method_draws[::2, :, -1] = np.nan
            reference[::2, :, -1] = np.nan
            ground_truth[::2, -1] = np.nan
    return Posteriors(method_draws, reference, ground_truth, weights)


def iterate_posteriors() -> Iterator[tuple[dict, Posteriors]]:
    """Yields each cell's record fields and posteriors, exact and weighted, all drawn from one
    generator in the grid's order.
    """
    rng = np.random.default_rng(0)
    for draws in DRAWS:
        for parameters in PARAMETERS:
            for kind in ('exact', 'weighted'):
                posteriors = simulate_posteriors(parameters, draws, kind, rng)
                cell = {
                    'part': 'speed',
                    'draws': draws,
                    'parameters': parameters,
                    'weighted': kind == 'weighted',
                    'input_gb': posteriors.draws.nbytes / 1e9,
                }
                yield cell, posteriors


def simulate_posterior_seed(kind: PosteriorKind, seed: int) -> Posteriors:
    """One seed's posteriors at 7 parameters and 1,000 draws, for the equality check."""
    rng = np.random.default_rng(seed)
    return simulate_posteriors(7, 1_000, kind, rng)


# =====================================================================================
# measures
# =====================================================================================


def measure_call(function: Callable, *args) -> tuple[float, float, object]:
    """The least time in seconds of `REPEATS` calls after a warm-up, the most memory in GB that
    one more call allocates, its input excluded, as Python's tracemalloc counts numpy's arrays,
    and the warm-up's result.
    """
    result = function(*args)
    seconds = min(timeit.repeat(partial(function, *args), number=1, repeat=REPEATS))
    tracemalloc.start()
    function(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return seconds, peak / 1e9, result


def measure_gap(expected: np.ndarray, actual: np.ndarray) -> tuple[float, bool]:
    """The largest absolute difference over the finite values, and whether every value lies
    within the tolerance, with NaN and inf in the same places.
    """
    within = np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
    within &= np.array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)  # (b, n)
    gap = float(np.max(np.abs(actual[finite] - expected[finite])))
    return gap, bool(within)


def measure_loo_gaps(expected: prediction.Loo, actual: prediction.Loo) -> tuple[float, float, bool]:
    """The largest differences in PSIS-LOO's ELPD and k̂, and whether both lie within the
    tolerance.
    """
    elpd_gap, elpd_within = measure_gap(expected.elpd, actual.elpd)
    khat_gap, khat_within = measure_gap(expected.khat, actual.khat)
    return elpd_gap, khat_gap, elpd_within and khat_within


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


# =====================================================================================
# both arms
# =====================================================================================


def measure_arms(
    records: Records,
    cell: dict,
    arguments: list,
    *,
    wrapper: Callable,
    own: Callable,
    compare: Callable,
) -> None:
    """Measures both arms on one cell's arguments and records each, the own arm with whether it
    returns the wrapper's numbers, which `compare` returns last.
    """
    wrapper_seconds, wrapper_peak, expected = measure_call(wrapper, *arguments)
    records.append({**cell, 'arm': 'wrapper', 'seconds': wrapper_seconds, 'peak_gb': wrapper_peak})
    own_seconds, own_peak, actual = measure_call(own, *arguments)
    within = compare(expected, actual)[-1]
    records.append(
        {
            **cell,
            'arm': 'own',
            'seconds': own_seconds,
            'peak_gb': own_peak,
            'within_tolerance': within,
        }
    )
