"""correctness.py defines how the posteriors of many simulated datasets are scored against the
ground truth they were drawn from.

The ranks take the draws of b posteriors, one per dataset, and their ground truth,
and calibration's other functions read the ranks:
- fractional ranks (where the ground truth falls within each posterior)
- simultaneous bands (whether the ranks' distribution stays where a calibrated method's would)
- coverage (how often the ground truth falls inside the central intervals at each level)
- coverage error (whether the intervals are too narrow or too wide, averaged over levels)
- absolute coverage error (how far coverage lies from the level, averaged over levels)

Recovery takes the same draws and ground truth and reads each posterior's mean and standard
deviation (SD):
- root-mean-square error or RMSE (how far the posterior means lie from the ground truth)
- normalized RMSE or NRMSE (the RMSE in the ground truth's SD, comparable across parameters)
- bias (which way the posterior means are off)
- correlation (whether the posterior means order the datasets as the ground truth does)
- z-score (how many posterior SDs each posterior mean lies from its ground truth)
- contraction (how far each posterior narrows the ground truth's spread across datasets)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from bayesvet import summaries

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
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The weighted share of each posterior's draws below its ground truth, a tie counted half.
    A calibrated method's ranks are uniform over the datasets.
    A parameter absent from a dataset gets a NaN rank there.
    """
    _refuse_invalid(draws, ground_truth)
    truth = ground_truth[:, None, :]  # (b, 1, p)
    # a tie counts half
    shares = (draws == truth) / 2  # (b, s, p)
    # the draws below are added in place, which saves an array of their size
    shares += draws < truth
    ranks = summaries.measure_mean(shares, weights)  # (b, p)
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
    at most 999, as bayesplot's ppc_pit_ecdf keeps at most 1,000 intervals.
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
    # each point's two tails at every count below it, computed once and looked up per sample
    counts = np.arange(count + 1)[:, None]  # (count + 1, 1)
    at_most = binom.cdf(counts, count, grid)  # (count + 1, g)
    at_least = binom.sf(counts - 1, count, grid)  # (count + 1, g)
    points = np.arange(len(grid))  # (g,)
    tails = np.minimum(at_most[below, points], at_least[below, points])  # (r, g)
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
    datasets = np.sum(~np.isnan(ranks), axis=0)  # (p,)
    return inside.sum(axis=1) / datasets  # (l, p)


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


# =====================================================================================
# recovery
# =====================================================================================


def rmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The root of the mean squared error of the posterior mean across datasets,
    in the parameter's unit. It is 0 when every posterior mean hits its ground truth.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.sqrt(np.nanmean(errors**2, axis=0))  # (p,)


def nrmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The RMSE in the ground truth's SD across datasets, so that parameters on different scales
    compare. It is 0 when every posterior mean hits its ground truth, and about 1 when every
    posterior mean sits at the ground truths' mean.
    """
    root_mean_square = rmse(draws, ground_truth, weights)  # (p,)
    spread = np.sqrt(_measure_truth_variance(ground_truth))  # (p,)
    return root_mean_square / spread  # (p,)


def bias(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The mean of the posterior mean minus the ground truth across datasets,
    in the parameter's unit. It is positive for estimates too high and negative for estimates
    too low, but errors of opposite sign cancel.
    """
    return np.nanmean(_measure_errors(draws, ground_truth, weights), axis=0)  # (p,)


def correlation(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """Pearson's r of the posterior means and the ground truth across datasets.
    It is 1 when the posterior means order and space the datasets as the ground truth does,
    whatever their shift or scale.
    """
    _refuse_invalid(draws, ground_truth)
    means = summaries.measure_mean(draws, weights)  # (b, p)
    # an absent parameter's NaN ground truth drops its dataset
    return summaries.correlate(means, ground_truth)  # (p,)


def z_score(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """How many posterior SDs each posterior mean lies from its ground truth
    (Schad, Betancourt & Vasishth, 2021, https://doi.org/10.1037/met0000275).
    It is near 0 for a posterior centered on the ground truth, and far from 0 for a posterior
    that is off, too narrow, or both.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return errors / summaries.measure_sd(draws, weights)  # (b, p)


def contraction(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """How far each posterior narrows the spread of the ground truth across datasets,
    which stands in for the prior (Schad, Betancourt & Vasishth, 2021).
    It is 1 for a posterior without uncertainty, 0 for one as wide as the ground truths' spread,
    and negative for one wider than it.
    """
    _refuse_invalid(draws, ground_truth)
    # 1 - the posterior variance over the ground truths' variance
    variances = summaries.measure_sd(draws, weights) ** 2  # (b, p)
    spread = _measure_truth_variance(ground_truth)  # (p,)
    contractions = 1 - variances / spread  # (b, p)
    return np.where(np.isnan(ground_truth), np.nan, contractions)  # (b, p)


# =====================================================================================
# helpers
# =====================================================================================
# the steps that several of the functions above share


def _refuse_invalid(draws: np.ndarray, ground_truth: np.ndarray) -> None:
    """Raises on a value no posterior or ground truth can hold, since a failed sampler yields
    no score. A NaN ground truth marks an absent parameter, whose draws are not read.
    """
    # whether all of a posterior's draws of a parameter are finite
    finite = np.isfinite(draws).all(axis=1)  # (b, p)
    if not np.all(finite | np.isnan(ground_truth)):
        raise ValueError('a draw of a present parameter is not finite')
    if np.any(np.isinf(ground_truth)):
        raise ValueError('a ground truth is infinite')


def _measure_coverage_errors(ranks: np.ndarray) -> np.ndarray:
    """Coverage minus level at each of the levels practitioners report."""
    return coverage(ranks, REPORTED_LEVELS) - REPORTED_LEVELS[:, None]  # (l, p)


def _measure_errors(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Each posterior mean minus its ground truth, NaN where the parameter is absent."""
    _refuse_invalid(draws, ground_truth)
    return summaries.measure_mean(draws, weights) - ground_truth  # (b, p)


def _measure_truth_variance(ground_truth: np.ndarray) -> np.ndarray:
    """The variance of each parameter's ground truth across the datasets that hold it,
    with ddof=1, which stands in for the prior's.
    """
    return np.nanvar(ground_truth, axis=0, ddof=1)  # (p,)
