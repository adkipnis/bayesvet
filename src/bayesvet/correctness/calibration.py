"""calibration.py defines functions to check the reliability of posterior uncertainty
quantification.

Simulation-based calibration (SBC) draws a ground truth from the prior, simulates a dataset from it
and fits the method's posterior to that dataset (Talts et al., 2018).
Under an exact posterior, the ground truth should behave like any other of its draws,
i.e. the ground truth's rank among the draws should be uniform over many datasets.
The probability integral transform (PIT) is the reason for this: any continuous random variable
passed through its own cumulative distribution function (CDF) is uniformly distributed.
The fractional rank r_i of dataset i is exactly the empirical CDF (ECDF) of its posterior
evaluated at the ground truth.

Posterior SBC checks calibration conditional on one observed dataset instead: it draws the ground
truth from the method's posterior given that dataset, simulates new data from it and fits the
observed and the new data together (Säilynoja et al., 2025). The ranks and bands below serve it
unchanged.

Coverage counts how often the ground truth falls inside the posterior's central x% credible
interval (CI). For example, the ground truth should be inside the 90% CI in 90% of the datasets.
Note that SBC already answers the question of coverage: the ground truth lies inside the central
x% CI exactly when its rank lies within x/2 of 1/2. Thus, uniform ranks give the nominal coverage
at every level. The converse does not hold though (coverage ignores on which side of the posterior
the ground truth falls).

The ECDF of the ranks against its bands shows how an approximated posterior fails.
The probabilistic calibration error (PCE) reduces this to a single number per parameter, the area
between the ECDF and that of uniform ranks. Coverage reduces the ECDF to the CIs a reader reports,
and offers an interpretable number per CI.

contents:
---------
fractional_ranks                  gets the relative position of the ground truth in its posterior
Bands                             holds the uncertainty bands around the ranks' ECDF
simultaneous_bands                tests the ranks' uniformity with simulated bands
probabilistic_calibration_error   measures how far the ranks are from uniform
coverage                          measures how often credible intervals hold the ground truth
coverage_error                    averages the error between observed and nominal coverage
absolute_coverage_error           removes the sign first, so symmetrical errors do not cancel
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from bayesvet.summaries import measure_mean
from bayesvet.utils import (
    compute_ecdf,
    find_absent_in_targets,
    mask_absent,
    measure_pit_area,
    refuse_non_finite,
    split_chunks,
)

# the rounding margin, under which a rank on an interval's edge counts as inside
EDGE_TOLERANCE = 1e-9

# average the coverage error for every CI from 50% to 99%
REPORTED_LEVELS = np.arange(50, 100) / 100  # (levels,)

# number of samples to determine the ECDF bands under uniformity (Säilynoja et al., 2022)
SIMULATIONS = 2000

# =====================================================================================
# simulation-based calibration
# =====================================================================================


def fractional_ranks(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """Returns the share of each posterior's draws below its ground truth.
    It is 0 for a ground truth below every draw and 1 for one above every draw.
    Optionally takes weights (e.g. from importance sampling).
    An absent parameter gets a NaN rank and is ignored by later functions.

    r_i = Σ_s w_s ([θ_is < θ*_i] + [θ_is = θ*_i]/2),
    with θ_is the draw s and θ*_i the ground truth of dataset i.
    The draws are weighted by the normalized weights w_s (1/s without weights).
    """
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    ranks = np.empty(ground_truth.shape)  # (b, p)
    count = len(draws)
    size = math.prod(draws.shape[1:])
    for chunk in split_chunks(count, size):
        block = draws[chunk]  # (chunk, s, p)
        # ensure the draws of present parameters are finite, also at a weight of 0
        refuse_non_finite(block.sum(axis=1), absent[chunk])
        # compare the draws with the ground truth in one byte each: 2 below, 1 tied, 0 above
        block_truth = ground_truth[chunk, None, :]  # (chunk, 1, p)
        doubled = np.add(block < block_truth, block <= block_truth, dtype=np.int8)  # (chunk, s, p)
        block_weights = None if weights is None else weights[chunk]  # (chunk, s)
        # finally, halve the weighted mean, so that a tie counts half
        ranks[chunk] = measure_mean(doubled, block_weights) / 2
    return mask_absent(ranks, ground_truth)  # (b, p)


@dataclass(frozen=True)
class Bands:
    """Simultaneous uncertainty bands around the ECDF of each parameter's ranks. The ECDF of
    uniform ranks leaves them anywhere on the grid only with a chosen probability (e.g. 5%).
    - grid: the points on which the ECDF and the bands are read
    - gamma: per parameter, the probability that a uniform ECDF leaves the bands at a single point

    Note that gamma is set below the chosen probability to correct for multiple testing.
    """

    grid: np.ndarray  # (g,)
    ecdf: np.ndarray  # (g, p), the share of ranks at or below each point
    lower: np.ndarray  # (g, p)
    upper: np.ndarray  # (g, p)
    gamma: np.ndarray  # (p,)


def simultaneous_bands(
    ranks: np.ndarray,  # (b, p)
    s: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> Bands:
    """Returns simultaneous bands at the given level around the ECDF of each parameter's ranks
    from s draws (Säilynoja et al., 2022).
    Weighted ranks leave the lattice and are not exactly uniform under importance sampling,
    which makes their bands approximate.

    The ECDF is the share of ranks at or below each point of the grid.
    F̂(x_j) = 1/N Σ_i [r_i <= x_j], with x_j = j/(s + 1) the grid points and N the datasets that
    hold the parameter. For uniform ranks, N F̂(x_j) ~ Binomial(N, x_j), with Q(q; N, x_j) denoting
    its q-quantile. The bands are thus Q(γ/2; N, x_j)/N and Q(1 - γ/2; N, x_j)/N.
    We simulate the pointwise level γ from `SIMULATIONS` samples of N uniform ranks,
    so that the ECDF of uniform ranks leaves the bands at some grid point with probability
    1 - level.
    """
    grid = _build_grid(s)  # (g,)
    datasets = np.count_nonzero(~np.isnan(ranks), axis=0)  # (p,)
    # a parameter absent from every dataset gets no ECDF and no bands
    ecdf = compute_ecdf(ranks, grid)  # (g, p)
    gamma = np.full(len(datasets), np.nan)  # (p,)
    lower = np.full_like(ecdf, np.nan)  # (g, p)
    upper = np.full_like(ecdf, np.nan)  # (g, p)
    # parameters may differ in how many of the b datasets they appear in
    # for every unique count, we need a separate simulation
    counts = np.unique(datasets[datasets > 0]).tolist()
    for count in counts:
        columns = datasets == count
        pointwise = _simulate_gamma(count, grid, level, rng)
        gamma[columns] = pointwise
        lower[:, columns] = (binom.ppf(pointwise / 2, count, grid) / count)[:, None]
        upper[:, columns] = (binom.ppf(1 - pointwise / 2, count, grid) / count)[:, None]
    return Bands(grid=grid, ecdf=ecdf, lower=lower, upper=upper, gamma=gamma)


def _build_grid(s: int) -> np.ndarray:
    """Returns the inner points j/(s + 1) of the ranks' lattice,
    thinned to at most 999 as in bayesplot.
    """
    step = s // 1000 + 1
    return np.arange(step, s + 1, step) / (s + 1)  # (g,)


def _simulate_gamma(count: int, grid: np.ndarray, level: float, rng: np.random.Generator) -> float:
    """Returns the pointwise level at which bands around the ECDF of `count` uniform values hold the
    chosen simultaneous level on the grid. It simulates many uniform samples and scores each
    by its most extreme point on the grid, the smallest two-sided binomial tail of its ECDF.
    Gamma is the (1 - level) quantile of these scores, so a share `level` of the samples stays
    inside bands at gamma on the whole grid.
    """
    widths = np.diff(grid, prepend=0.0, append=1.0)  # (g + 1,)
    bins = rng.multinomial(count, widths, size=SIMULATIONS)  # (sims, g + 1)
    below = np.cumsum(bins[:, :-1], axis=1)  # (sims, g)
    outcomes = np.arange(count + 1)[:, None]  # (count + 1, 1)
    at_most = binom.cdf(outcomes, count, grid)  # (count + 1, g)
    at_least = binom.sf(outcomes - 1, count, grid)  # (count + 1, g)
    points = np.arange(len(grid))  # (g,)
    tails = np.minimum(at_most[below, points], at_least[below, points])  # (sims, g)
    scores = 2 * tails.min(axis=1)  # (sims,)
    return float(np.quantile(scores, 1 - level))


def probabilistic_calibration_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns the probabilistic calibration error (PCE) of each parameter, i.e. the area between
    the ECDF of its ranks and the diagonal (Dheur & Ben Taieb, 2023).
    It is near 0 for a calibrated method and grows with any miscalibration (e.g. posteriors that are
    shifted or too narrow). It reaches 1/2 if every ground truth lies below (or above) all draws.
    Unlike the coverage errors, it also depends on which side of the posterior the ground truth
    falls.

    The PCE is closely related to `agreement.pit_distance`. Both measure the area between the ECDF
    of PITs and the diagonal, but for different PITs. The PIT distance uses the PITs of a
    candidate's draws in the reference posterior of one dataset. The PCE uses the PITs of the ground
    truths in the method's posteriors across datasets (i.e. their ranks).

    Even a calibrated method scores above 0, i.e. about 0.31/√b on b datasets (Shepp, 1982), plus
    up to 1/(3s) from s draws, so compare methods at equal b and s.

    PCE = ∫_0^1 |F̂(u) - u| du, with F̂ the ECDF of the ranks.
    """
    errors = np.full(ranks.shape[1], np.nan)  # (p,)
    for column in range(ranks.shape[1]):
        # an absent parameter has a NaN rank
        present = ranks[~np.isnan(ranks[:, column]), column]
        if present.size:
            errors[column] = measure_pit_area(present)
    return errors  # (p,)


# =====================================================================================
# coverage
# =====================================================================================


def coverage(
    ranks: np.ndarray,  # (b, p)
    levels: np.ndarray,  # (levels,)
) -> np.ndarray:
    """Returns the share of datasets whose ground truth lies inside the posterior's central CI
    at each level. It equals the level for a calibrated method.
    A ground truth on the edge of a CI counts as inside. An absent parameter is ignored.

    coverage(α) = 1/N Σ_i [(1 - α)/2 <= r_i <= (1 + α)/2],
    with α the level (e.g. 0.95) and N the datasets that hold the parameter.
    """
    # instead of computing the CI bounds, we check if the rank lies within level/2 of 1/2
    distances = np.abs(ranks - 1 / 2)  # (b, p)
    inside = distances <= levels[:, None, None] / 2 + EDGE_TOLERANCE  # (levels, b, p)
    # NaN ranks of absent parameters are neither inside nor counted as datasets
    datasets = np.count_nonzero(~np.isnan(ranks), axis=0)  # (p,)
    covered = inside.sum(axis=1)  # (levels, p)
    # a parameter absent from every dataset gets 0 / 0, i.e. no coverage
    with np.errstate(invalid='ignore'):
        return covered / datasets  # (levels, p)


def coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns the mean difference between observed and nominal coverage
    over every CI from 50% to 99%.
    It is 0 for a calibrated method, negative for CIs that are too narrow and positive for CIs
    that are too wide. Errors of opposite sign cancel.

    coverage-error = 1/L Σ_α (c_α - α), with c_α the coverage at each of the L levels
    α = 0.50, 0.51, ..., 0.99.
    """
    return _measure_coverage_errors(ranks).mean(axis=0)  # (p,)


def absolute_coverage_error(
    ranks: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns the mean absolute difference between observed and nominal coverage
    over the same CIs, so errors of opposite sign do not cancel.
    Even a calibrated method scores above 0, and more so on fewer datasets,
    so compare methods at equal b.

    absolute-coverage-error = 1/L Σ_α |c_α - α|, over the same L levels as `coverage_error`.
    """
    return np.abs(_measure_coverage_errors(ranks)).mean(axis=0)  # (p,)


def _measure_coverage_errors(ranks: np.ndarray) -> np.ndarray:
    """Returns observed minus nominal coverage at every reported level."""
    return coverage(ranks, REPORTED_LEVELS) - REPORTED_LEVELS[:, None]  # (levels, p)
