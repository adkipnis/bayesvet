"""power.py checks on which marginals the PIT distance detects an error more often than the
Wasserstein-1 distance (W1), on simulated draws.

W1 weights the gap between two distribution functions by length, and the PIT distance (based on the
probability integral transform) weights it by probability. Thus, a long tail or an empty stretch
between two modes should make W1 noisier, but not the PIT distance.

The setup was fixed before the first run, except for the errors `lower` and `wide`, the W1 in units
of the parameter and the marginal `t`, which were added after it:
- draws: 1,000 independent draws per sample.
- threshold: the 95% quantile of a distance over 5,000 pairs of samples without an error, for each
  marginal and setting on its own.
- power: the share of 5,000 pairs with an error that score above the threshold. Both distances
  score the same pairs.
- units of W1: those of the parameter (the conventional W1) and the SDs of the reference's draws (as
  `agreement.w1_distance` returns it).
- control: 5,000 further pairs without an error, which should exceed the threshold in 5%.

The marginals and the errors of the candidate:
- tails: a scale σ with log σ ~ N(0, log_sd²). As log σ² = 2 log σ, scoring σ² instead of σ doubles
  the log_sd.
    - shift, lower: log σ is shifted by 0.1 or -0.1 of its SDs.
    - narrow, wide: the SD of log σ is multiplied or divided by 0.85.
    - cut: the upper 5% of the distribution are missing (the rest is renormalized).
- modes: two equally likely normal modes with an SD of 1, which lie `gap` apart.
    - shift: both modes are shifted by 0.2.
    - weights: the upper mode holds 55% of the mass.
- t: a t distribution, whose two tails get longer with fewer degrees of freedom.
    - shift: the candidate is shifted by 0.1.

pipeline:
---------
the scores of every pair                                    simulate
-> the power of both distances and their difference         measure_power

Run from the repo root (`--workers` changes the time, but not the numbers):

    uv run --group experiments python experiments/pit-distance/power.py --workers 8
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from scipy.stats import norm, wasserstein_distance

from bayesvet import agreement

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'forms'))  # forms.py is a script, not a package module
from forms import read_cell  # noqa: E402

# =====================================================================================
# the setup
# =====================================================================================

DRAWS = 1_000
PAIRS = 5_000
RESAMPLES = 2_000
SEED = 20261229

LOG_SDS = (0.1, 0.3, 0.5, 1.0, 2.0)
GAPS = (0.0, 3.0, 6.0, 10.0)
FREEDOMS = (np.inf, 10.0, 5.0, 3.0, 2.0)  # infinite degrees of freedom give a normal

Marginal = Literal['tails', 'modes', 't']
# 'null' sets the threshold, and 'control' checks it on further pairs without an error
TailError = Literal['null', 'control', 'shift', 'narrow', 'cut', 'lower', 'wide']
ModeError = Literal['null', 'control', 'shift', 'weights']
TError = Literal['null', 'control', 'shift']
Units = Literal['parameter', 'reference_sds']


# =====================================================================================
# the simulation
# =====================================================================================


def simulate(workers: int) -> pd.DataFrame:
    """Scores every pair of samples by both distances, one row per pair."""
    cells = []
    for index, error in enumerate(get_args(TailError)):
        # every log_sd takes the same normal draws, so only W1 changes over the log_sds
        # (the last number tells the streams of the errors apart)
        stream = [SEED, 0, 5 * index]
        cells += [('tails', log_sd, error, stream) for log_sd in LOG_SDS]
    for index, (error, gap) in enumerate(product(get_args(ModeError), GAPS)):
        cells += [('modes', gap, error, [SEED, 1, 25 + index])]
    for index, (error, freedom) in enumerate(product(get_args(TError), FREEDOMS)):
        cells += [('t', freedom, error, [SEED, 2, index])]
    with ProcessPoolExecutor(workers) as pool:
        return pd.concat(pool.map(_score_cell, cells), ignore_index=True)


def _score_cell(
    cell: tuple[Marginal, float, TailError | ModeError | TError, list[int]],
) -> pd.DataFrame:
    """Scores the pairs of one marginal, setting and error by both distances."""
    marginal, setting, error, stream = cell
    rng = np.random.default_rng(stream)
    match marginal:
        case 'tails':
            log_candidate, log_reference = _sample_log_scales(error, rng)  # (b, s, 1) each
            candidate = np.exp(setting * log_candidate)  # (b, s, 1)
            reference = np.exp(setting * log_reference)  # (b, s, 1)
        case 'modes':
            candidate, reference = _sample_modes(error, setting, rng)  # (b, s, 1) each
        case 't':
            candidate, reference = _sample_t(error, setting, rng)  # (b, s, 1) each
    w1 = [wasserstein_distance(*pair) for pair in zip(candidate[:, :, 0], reference[:, :, 0])]
    return pd.DataFrame(
        {
            'marginal': marginal,
            'setting': setting,
            'error': error,
            'pit': agreement.pit_distance(candidate, reference)[:, 0],
            'w1_parameter': w1,
            'w1_reference_sds': agreement.w1_distance(candidate, reference)[:, 0],
        }
    )


def _sample_log_scales(error: TailError, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Samples (log σ)/log_sd for the candidate and the reference."""
    shape = (PAIRS, DRAWS, 1)
    reference = rng.standard_normal(shape)  # (b, s, 1)
    if error == 'cut':
        # the candidate misses the upper 5% of the reference's distribution
        return norm.ppf(0.95 * rng.uniform(size=shape)), reference
    candidate = rng.standard_normal(shape)  # (b, s, 1)
    if error == 'shift':
        candidate += 0.1
    if error == 'lower':
        candidate -= 0.1
    if error == 'narrow':
        candidate *= 0.85
    if error == 'wide':
        candidate /= 0.85
    return candidate, reference


def _sample_modes(
    error: ModeError, gap: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Samples the candidate and the reference from two modes that lie `gap` apart."""
    shape = (PAIRS, DRAWS, 1)
    upper_weight = 0.55 if error == 'weights' else 0.5
    samples = []
    for weight in (upper_weight, 0.5):
        signs = np.where(rng.uniform(size=shape) < weight, 1, -1)  # (b, s, 1)
        samples += [signs * gap / 2 + rng.standard_normal(shape)]
    candidate, reference = samples
    if error == 'shift':
        candidate += 0.2
    return candidate, reference


def _sample_t(
    error: TError, freedom: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Samples the candidate and the reference from a t distribution."""
    shape = (PAIRS, DRAWS, 1)
    # numpy's sampler returns NaN for infinite degrees of freedom
    if np.isinf(freedom):
        candidate, reference = rng.standard_normal((2, *shape))  # (b, s, 1) each
    else:
        candidate, reference = rng.standard_t(freedom, size=(2, *shape))  # (b, s, 1) each
    if error == 'shift':
        candidate = candidate + 0.1
    return candidate, reference


# =====================================================================================
# the power
# =====================================================================================


def measure_power(scores: pd.DataFrame) -> pd.DataFrame:
    """Computes the power of both distances in percent and their difference (PIT distance minus W1)
    with its 95% bootstrap interval, one row per marginal, setting, error and units of W1. The
    verdict follows the forms experiment, with a margin of 5 points.
    """
    rows = []
    for (marginal, setting), cell in scores.groupby(['marginal', 'setting'], sort=False):
        for error, units in product(cell['error'].unique(), get_args(Units)):
            if error == 'null':
                continue  # these pairs set the threshold
            if marginal == 'modes' and setting == 0 and error == 'weights':
                continue  # without a gap, the weights of the modes change nothing
            distances = ['pit', f'w1_{units}']
            null = cell.loc[cell['error'] == 'null', distances].to_numpy()  # (b, 2)
            scored = cell.loc[cell['error'] == error, distances].to_numpy()  # (b, 2)
            pit, w1 = _detect(null, scored)
            low, high = _bootstrap_difference(null, scored)
            rows += [
                {
                    'marginal': marginal,
                    'setting': setting,
                    'error': error,
                    'w1_units': units,
                    'pit': pit,
                    'w1': w1,
                    'difference': pit - w1,
                    'low': low,
                    'high': high,
                    'verdict': read_cell(low, high),
                }
            ]
    return pd.DataFrame(rows)


def _detect(
    null: np.ndarray,  # (b, 2)
    scored: np.ndarray,  # (b, 2)
) -> np.ndarray:
    """Computes the percentage of pairs that each distance scores above its threshold."""
    thresholds = np.quantile(null, 0.95, axis=0)  # (2,)
    return 100 * np.mean(scored > thresholds, axis=0)  # (2,)


def _bootstrap_difference(
    null: np.ndarray,  # (b, 2)
    scored: np.ndarray,  # (b, 2)
) -> tuple[float, float]:
    """Computes the 95% bootstrap interval of the difference in power. We resample the pairs with
    and without the error, as the threshold is estimated too.
    """
    rng = np.random.default_rng(SEED)
    differences = np.empty(RESAMPLES)
    for resample in range(RESAMPLES):
        null_pairs = rng.integers(PAIRS, size=PAIRS)  # (b,)
        scored_pairs = rng.integers(PAIRS, size=PAIRS)  # (b,)
        pit, w1 = _detect(null[null_pairs], scored[scored_pairs])
        differences[resample] = pit - w1
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=1, help='processes to score the cells with')
    # fmt: on
    scores = simulate(parser.parse_args().workers)
    scores.to_parquet(HERE / 'power-scores.parquet')
    power = measure_power(scores)
    power.to_csv(HERE / 'power.csv', index=False)
    print(power.to_string(float_format='%.2f'))
