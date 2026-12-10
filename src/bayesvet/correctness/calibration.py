"""calibration.py defines functions to check the reliability of posterior uncertainty
quantification.

Simulation-based calibration (SBC) draws a ground truth from the prior, simulates a dataset from it
and fits the method's posterior to that dataset
(Talts et al., 2018, https://arxiv.org/abs/1804.06788).
An exact posterior holds the ground truth like one more of its draws, which makes the ground truth's
rank among the draws uniform over many datasets, and ranks piled at both ends, in the middle or at
one end mark posteriors too narrow, too wide or biased.
Coverage reads the same ranks as intervals, since the ground truth lies inside the central interval
at a level when its rank lies within half that level of 1/2, which happens in a share of datasets
equal to the level for a calibrated method.

contents:
---------
Bands                     holds the bands around the ranks' empirical distribution function (ECDF)
fractional_ranks          places the ground truth within each posterior
simultaneous_bands        builds the bands that a calibrated method's ECDF stays inside
coverage                  measures how often the central intervals hold the ground truth
coverage_error            averages coverage minus level over the reported levels
absolute_coverage_error   averages the absolute value of coverage minus level
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from bayesvet import utils

# ranks k/s land on the edges of some levels, and the roundoff of k/s, of the level or of a
# weighted sum would put some of those outside
# the tolerance lies far above that roundoff and far below the gap 1/s between ranks
EDGE_TOLERANCE = 1e-9

# the levels of the central intervals practitioners report, which the coverage errors average
REPORTED_LEVELS = np.arange(50, 100) / 100  # (l,)

# the uniform samples that set the bands' pointwise level
# (Säilynoja, Bürkner & Vehtari, 2022, https://doi.org/10.1007/s11222-022-10090-6)
SIMULATIONS = 2000


@dataclass(frozen=True)
class Bands:
    """Simultaneous bands around the empirical distribution function (ECDF) of each parameter's
    ranks, which a calibrated method's ECDF leaves somewhere on the grid with probability
    1 - level.
    - grid: the points the ECDF and the bands are read at, inner points of the ranks' lattice
    - gamma: the pointwise level that gives the simultaneous one, per parameter
    """

    grid: np.ndarray  # (g,)
    ecdf: np.ndarray  # (g, p), the share of ranks at or below each point
    lower: np.ndarray  # (g, p), as a share
    upper: np.ndarray  # (g, p), as a share
    gamma: np.ndarray  # (p,)


def fractional_ranks(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The weighted share of each posterior's draws below its ground truth (a tie counted half).
    It is 0 for a ground truth below every draw and 1 for one above every draw.
    A parameter absent from a dataset gets a NaN rank there, which the other functions leave out.
    """
    utils.refuse_invalid(draws, ground_truth)
    truth = ground_truth[:, None, :]  # (b, 1, p)
    # a tie counts half
    shares = (draws == truth) / 2  # (b, s, p)
    # the draws below are added in place, which saves an array of their size
    shares += draws < truth
    ranks = utils.measure_mean(shares, weights)  # (b, p)
    return utils.mask_absent(ranks, ground_truth)  # (b, p)


def simultaneous_bands(
    ranks: np.ndarray,  # (b, p)
    s: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> Bands:
    """Simultaneous bands at the given level around the ECDF of each parameter's ranks from s draws
    (Säilynoja, Bürkner & Vehtari, 2022).
    Weighted ranks leave the lattice and are not exactly uniform under importance sampling,
    which makes their bands approximate.
    """
    grid = _build_grid(s)  # (g,)
    datasets = np.sum(~np.isnan(ranks), axis=0)  # (p,)
    ecdf = _read_ecdf(ranks, grid) / datasets  # (g, p)
    gamma = np.empty(len(datasets))  # (p,)
    lower = np.empty_like(ecdf)  # (g, p)
    upper = np.empty_like(ecdf)  # (g, p)
    # one simulation per count of datasets, in ascending order, so one seed gives one Bands
    for count in np.unique(datasets).tolist():
        columns = datasets == count
        pointwise = _simulate_gamma(count, grid, level, rng)
        gamma[columns] = pointwise
        lower[:, columns] = (binom.ppf(pointwise / 2, count, grid) / count)[:, None]
        upper[:, columns] = (binom.ppf(1 - pointwise / 2, count, grid) / count)[:, None]
    return Bands(grid=grid, ecdf=ecdf, lower=lower, upper=upper, gamma=gamma)


def _build_grid(s: int) -> np.ndarray:
    """Every step-th inner point j/(s + 1) of the ranks' lattice, with the smallest step that keeps
    at most 999 points, as bayesplot's ppc_pit_ecdf keeps at most 1,000 intervals.
    A calibrated rank falls below each point as often as a uniform value does.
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
    """The pointwise level at which bands around the ECDF of `count` uniform values hold the
    simultaneous level on the grid.
    """
    # a sample's ECDF on the grid counts its values in the bins between the points
    widths = np.diff(grid, prepend=0.0, append=1.0)  # (g + 1,)
    bins = rng.multinomial(count, widths, size=SIMULATIONS)  # (r, g + 1)
    below = np.cumsum(bins[:, :-1], axis=1)  # (r, g)
    # each point's two tails at every count below it, computed once and looked up per sample
    counts = np.arange(count + 1)[:, None]  # (count + 1, 1)
    at_most = binom.cdf(counts, count, grid)  # (count + 1, g)
    at_least = binom.sf(counts - 1, count, grid)  # (count + 1, g)
    points = np.arange(len(grid))  # (g,)
    tails = np.minimum(at_most[below, points], at_least[below, points])  # (r, g)
    # the (1 - level) quantile of each sample's smallest two-sided tail
    return float(np.quantile(2 * tails.min(axis=1), 1 - level))


def coverage(
    ranks: np.ndarray,  # (b, p)
    levels: np.ndarray,  # (l,)
) -> np.ndarray:
    """The share of datasets whose ground truth lies inside the posterior's central interval at each
    level, read off the ranks.
    It equals the level for a calibrated method.
    A rank on an interval's edge counts inside.
    """
    distances = np.abs(ranks - 1 / 2)  # (b, p)
    # an absent parameter's NaN rank falls inside no interval and counts in no dataset
    inside = distances <= levels[:, None, None] / 2 + EDGE_TOLERANCE  # (l, b, p)
    datasets = np.sum(~np.isnan(ranks), axis=0)  # (p,)
    return inside.sum(axis=1) / datasets  # (l, p)


def coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """The mean of coverage minus level over the levels 0.50 to 0.99, in steps of 0.01.
    It is 0 for a calibrated method, negative for intervals too narrow and positive for intervals
    too wide, but errors of opposite sign at different levels cancel.
    """
    return _measure_coverage_errors(ranks).mean(axis=0)  # (p,)


def absolute_coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """The mean of the absolute value of coverage minus level over the levels 0.50 to 0.99,
    in steps of 0.01.
    It lies near 0 for a calibrated method, and errors of opposite sign do not cancel.
    Its floor grows as the datasets grow fewer, so methods compare at equal b.
    """
    return np.abs(_measure_coverage_errors(ranks)).mean(axis=0)  # (p,)


# =====================================================================================
# helpers
# =====================================================================================
# the steps that several of the functions above share


def _measure_coverage_errors(ranks: np.ndarray) -> np.ndarray:
    """Coverage minus level at each of the levels practitioners report."""
    return coverage(ranks, REPORTED_LEVELS) - REPORTED_LEVELS[:, None]  # (l, p)
