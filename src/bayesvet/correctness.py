"""correctness.py defines how the posteriors of many simulated datasets are scored against the
ground truth they were drawn from.

The ranks take the draws of b posteriors, one per dataset, and their ground truth,
and calibration's other functions read the ranks:
- fractional ranks (where the ground truth falls within each posterior)
- simultaneous bands (whether the ranks' distribution stays where a calibrated method's would)
- coverage (how often the ground truth falls inside the central intervals at each level)
- coverage error (whether the intervals are too narrow or too wide, averaged over levels)
- absolute coverage error (how far coverage lies from the level, averaged over levels)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

# ranks k/s land on the edges of some levels, and the roundoff of their weighted sum would put
# some of those outside; the tolerance lies far above that roundoff and far below the gap 1/s
# between ranks
EDGE_TOLERANCE = 1e-9

# the levels of the central intervals practitioners report, which the coverage errors average
REPORTED_LEVELS = np.arange(50, 100) / 100  # (l,)

# the uniform samples that set the bands' pointwise level
# (Säilynoja, Bürkner & Vehtari, 2022, https://doi.org/10.1007/s11222-022-10090-6)
SIMULATIONS = 2000


@dataclass(frozen=True)
class Bands:
    """Simultaneous bands around the empirical distribution function (ECDF) of each parameter's
    ranks, which a calibrated method's ECDF leaves at the bands' level over the whole grid.
    - grid: the points the ECDF and the bands are read at, the inner points j/(s + 1) of the
      ranks' lattice, where a calibrated rank falls below a point as often as a uniform value
    - gamma: the pointwise level that gives the simultaneous one, per parameter
    """

    grid: np.ndarray  # (g,)
    ecdf: np.ndarray  # (g, p), the share of ranks at or below each point
    lower: np.ndarray  # (g, p), as a share
    upper: np.ndarray  # (g, p), as a share
    gamma: np.ndarray  # (p,)


# =====================================================================================
# calibration
# =====================================================================================


def fractional_ranks(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    log_weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The weighted share of each posterior's draws below its ground truth, a tie counted half.
    A calibrated method's ranks are uniform over the datasets.
    A parameter absent from a dataset gets a NaN rank there.
    """
    _refuse_invalid(draws, ground_truth, log_weights)
    weights = _normalize_weights(log_weights, draws.shape[:2])  # (b, s)
    truth = ground_truth[:, None, :]  # (b, 1, p)
    shares = (draws < truth) + (draws == truth) / 2  # (b, s, p)
    ranks = np.einsum('bs,bsp->bp', weights, shares)  # (b, p)
    return np.where(np.isnan(ground_truth), np.nan, ranks)  # (b, p)


def simultaneous_bands(
    ranks: np.ndarray,  # (b, p)
    s: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> Bands:
    """Bands around the ECDF of each parameter's ranks from s draws, which a calibrated method's
    ECDF leaves anywhere on the grid in 1 - level of its simulations
    (Säilynoja, Bürkner & Vehtari, 2022). Each parameter counts the datasets that hold it.
    Weighted ranks leave the lattice and are not exactly uniform under importance sampling,
    so their bands are approximate.
    """
    grid = _build_grid(s)  # (g,)
    held = np.sum(~np.isnan(ranks), axis=0)  # (p,)
    ecdf = _read_ecdf(ranks, grid) / held  # (g, p)
    gamma = np.empty(len(held))  # (p,)
    lower = np.empty_like(ecdf)  # (g, p)
    upper = np.empty_like(ecdf)  # (g, p)
    # one simulation per count of datasets, in ascending order, so one seed gives one Bands
    for count in np.unique(held):
        columns = held == count
        gamma[columns] = _simulate_gamma(int(count), grid, level, rng)
        lower[:, columns] = binom.ppf(gamma[columns] / 2, count, grid[:, None]) / count
        upper[:, columns] = binom.ppf(1 - gamma[columns] / 2, count, grid[:, None]) / count
    return Bands(grid=grid, ecdf=ecdf, lower=lower, upper=upper, gamma=gamma)


def _build_grid(s: int) -> np.ndarray:
    """Every m-th inner point j/(s + 1) of the ranks' lattice, with the smallest m that keeps at
    most 999, as bayesplot's ppc_pit_ecdf keeps at most 1,000 intervals.
    """
    step = s // 1000 + 1
    return np.arange(step, s + 1, step) / (s + 1)  # (g,)


def _read_ecdf(ranks: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """How many of each parameter's ranks lie at or below each point of the grid."""
    # np.sort puts NaN last, above every point
    ordered = np.sort(ranks, axis=0)  # (b, p)
    counts = np.empty((len(grid), ranks.shape[1]))  # (g, p)
    for parameter in range(ranks.shape[1]):
        counts[:, parameter] = np.searchsorted(ordered[:, parameter], grid, side='right')
    return counts  # (g, p)


def _simulate_gamma(count: int, grid: np.ndarray, level: float, rng: np.random.Generator) -> float:
    """The (1 - level) quantile, over uniform samples of `count` values, of each sample's
    smallest two-sided binomial tail on the grid.
    """
    # a sample's ECDF on the grid counts its values in the bins between the points
    widths = np.diff(grid, prepend=0.0, append=1.0)  # (g + 1,)
    bins = rng.multinomial(count, widths, size=SIMULATIONS)  # (r, g + 1)
    below = np.cumsum(bins[:, :-1], axis=1)  # (r, g)
    tails = np.minimum(binom.cdf(below, count, grid), binom.sf(below - 1, count, grid))  # (r, g)
    return float(np.quantile(2 * tails.min(axis=1), 1 - level))


def coverage(
    ranks: np.ndarray,  # (b, p)
    levels: np.ndarray,  # (l,)
) -> np.ndarray:
    """The share of datasets whose ground truth lies inside the posterior's central interval
    at each level, read off the ranks.
    A calibrated method's coverage equals the level.
    """
    distances = np.abs(ranks - 1 / 2)  # (b, p)
    # an absent parameter's NaN rank falls inside no interval and counts in no dataset
    inside = distances <= levels[:, None, None] / 2 + EDGE_TOLERANCE  # (l, b, p)
    held = np.sum(~np.isnan(ranks), axis=0)  # (p,)
    return inside.sum(axis=1) / held  # (l, p)


def coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """The mean of coverage minus level over the levels 0.50, 0.51, ..., 0.99.
    It is negative for intervals too narrow, positive for intervals too wide and 0 for a
    calibrated method, but errors of opposite sign at different levels cancel.
    """
    return _measure_coverage_errors(ranks).mean(axis=0)  # (p,)


def absolute_coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """The mean of the absolute difference between coverage and level over the levels 0.50,
    0.51, ..., 0.99, so that errors of opposite sign do not cancel.
    Its floor grows as the datasets grow fewer, so methods compare at equal b.
    """
    return np.abs(_measure_coverage_errors(ranks)).mean(axis=0)  # (p,)


def _measure_coverage_errors(ranks: np.ndarray) -> np.ndarray:
    """Coverage minus level at each of the levels practitioners report."""
    return coverage(ranks, REPORTED_LEVELS) - REPORTED_LEVELS[:, None]  # (l, p)


# =====================================================================================
# the inputs
# =====================================================================================


def _refuse_invalid(
    draws: np.ndarray, ground_truth: np.ndarray, log_weights: np.ndarray | None
) -> None:
    """Raises on a value no posterior or ground truth can hold, since a failed sampler yields
    no score. A NaN ground truth marks an absent parameter, whose draws are not read.
    """
    present = ~np.isnan(ground_truth)[:, None, :]  # (b, 1, p)
    if not np.all(np.isfinite(draws) | ~present):
        raise ValueError('a draw of a present parameter is not finite')
    if np.any(np.isinf(ground_truth)):
        raise ValueError('a ground truth is infinite')
    # a log weight of -inf is a weight of zero
    if log_weights is not None and np.any(np.isnan(log_weights) | (log_weights == np.inf)):
        raise ValueError('a log weight is NaN or +inf')


def _normalize_weights(log_weights: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Each dataset's weights, summing to 1, equal without log weights."""
    if log_weights is None:
        return np.full(shape, 1 / shape[1])  # (b, s)
    return np.exp(log_weights - logsumexp(log_weights, axis=1, keepdims=True))  # (b, s)
