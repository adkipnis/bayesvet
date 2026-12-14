"""marginals.py defines functions to check how closely the marginal posteriors of a candidate
match those of a reference.

Each metric takes the draws of the candidate and of the reference, with one row per draw and one
column per parameter. The two may differ in their number of draws. For comparability over
parameters, we measure the mean difference and the Wasserstein-1 distance (W1) in reference
standard deviations (SDs).

The formulas below read, for one parameter, the mean μ_c and SD σ_c of the candidate's draws and
the mean μ_r and SD σ_r of the reference's, whose SDs divide their sums by s - 1 and s' - 1.

The metric that detects each difference best (verdicts in experiments/forms):
- mean difference: location (as does W1)
- sigma ratio: spread
- W1: bulk shape, tails, asymmetry and a stuck chain
Note that no marginal metric detects broken correlations or curved dependence.

contents:
---------
mean_difference   measures the difference in location
sigma_ratio       measures the difference in spread
wasserstein       measures any difference in distribution
correlation       measures how faithfully the candidate's posterior means follow the reference's
"""

from __future__ import annotations

import math

import numpy as np

from bayesvet.utils import correlate, measure_mean, measure_moments, split_chunks

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def mean_difference(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's, in reference SDs.
    It is 0 for a candidate centered on the reference, positive for one shifted above it and
    negative for one shifted below it.

    mean difference = (μ_c - μ_r)/σ_r
    """
    candidate_means = measure_mean(candidate)  # (p,)
    reference_means, reference_sds = measure_moments(reference)  # (p,), (p,)
    difference = candidate_means - reference_means  # (p,)
    return difference / reference_sds  # (p,)


def sigma_ratio(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior SD over the reference's.
    It is 1 for a candidate as wide as the reference, above 1 for a wider one and below 1 for a
    narrower one.

    sigma ratio = σ_c/σ_r
    """
    _, candidate_sds = measure_moments(candidate)  # (p,)
    _, reference_sds = measure_moments(reference)  # (p,)
    return candidate_sds / reference_sds  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """W1 (i.e. the earth mover's distance) between the marginal posteriors of the candidate and
    the reference, in reference SDs.
    It is 0 for equal marginals and grows with any difference between them (e.g. in location,
    spread or shape). Note that it equals the absolute mean difference for a pure shift.

    W1 = ∫|F_c(x) - F_r(x)| dx/σ_r, with F_c and F_r the empirical distribution functions of the
    candidate's and the reference's draws.
    """
    _, reference_sds = measure_moments(reference)  # (p,)
    s, p = candidate.shape
    s_reference = len(reference)
    candidate_indices, reference_indices, widths = _merge_levels(s, s_reference)  # (u,) each
    distances = np.empty(p)
    # W1 is the area between the quantile functions (Ramdas et al., 2017,
    # https://arxiv.org/abs/1509.02237), which step at the levels i/s and j/s' and read the
    # draws in order
    for chunk in split_chunks(p, s + s_reference):
        candidate_ordered = _sort_columns(candidate[:, chunk])  # (chunk, s)
        # NaN sorts last and an infinity to either end
        if not np.all(np.isfinite(candidate_ordered[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        reference_ordered = _sort_columns(reference[:, chunk])  # (chunk, s')
        candidate_quantiles = candidate_ordered[:, candidate_indices]  # (chunk, u)
        reference_quantiles = reference_ordered[:, reference_indices]  # (chunk, u)
        # rows in C order give each row's sum one order, whatever the chunk
        differences = np.subtract(candidate_quantiles, reference_quantiles, order='C')  # (chunk, u)
        gaps = np.abs(differences, out=differences)  # (chunk, u)
        distances[chunk] = np.einsum('ku,u->k', gaps, widths)
    return distances / reference_sds  # (p,)


def _sort_columns(
    draws: np.ndarray,  # (s, chunk)
) -> np.ndarray:
    """Returns each column's draws in ascending order as a row."""
    # a copy in C order sorts its rows faster than np.sort sorts the transposed view
    rows = draws.T.copy()  # (chunk, s)
    rows.sort()
    return rows  # (chunk, s)


def _merge_levels(s: int, s_reference: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns, on each interval between the levels i/s and j/s' merged, the index of the draw
    that each quantile function reads, and the interval's width.
    """
    common = math.lcm(s, s_reference)
    # the levels in units of 1/common, an integer each
    candidate_step = common // s
    reference_step = common // s_reference
    candidate_levels = np.arange(1, s + 1) * candidate_step  # (s,)
    reference_levels = np.arange(1, s_reference + 1) * reference_step  # (s',)
    levels = np.union1d(candidate_levels, reference_levels)  # (u,)
    # on the interval up to level a/common, a quantile function of step c reads draw ⌈a/c⌉ - 1
    candidate_indices = (levels - 1) // candidate_step  # (u,)
    reference_indices = (levels - 1) // reference_step  # (u,)
    widths = np.diff(levels, prepend=0) / common  # (u,)
    return candidate_indices, reference_indices, widths


# =====================================================================================
# the metric across datasets
# =====================================================================================


def correlation(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """Pearson's r of the posterior means of the candidate and the reference across datasets.
    It is 1 for a candidate whose posterior means order and space the datasets as the reference's
    do (whatever their shift or scale) and near 0 for one whose posterior means are unrelated to
    them.

    r = Σ_i (μ_ci - μ̄_c)(μ_ri - μ̄_r)/√(Σ_i (μ_ci - μ̄_c)² Σ_i (μ_ri - μ̄_r)²), with μ_ci and μ_ri
    the means of dataset i, the candidate's weighted by the normalized weights w_s (1/s without
    weights), and μ̄_c and μ̄_r their means over the N datasets that hold the parameter.
    """
    absent = _find_absent(reference)  # (b, p)
    candidate_means = measure_mean(candidate, weights, absent)  # (b, p)
    reference_means = measure_mean(reference, absent=absent)  # (b, p), NaN where absent
    # an absent parameter's NaN reference mean drops its dataset
    return correlate(candidate_means, reference_means)  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _find_absent(
    reference: np.ndarray,  # (b, s', p)
) -> np.ndarray:
    """Returns where a parameter is absent from a dataset, i.e. where all its reference draws
    are NaN. Only the parameters whose first reference draw is NaN are read in full.
    """
    absent = np.isnan(reference[:, 0])  # (b, p)
    datasets, parameters = np.nonzero(absent)  # (shortlisted,), (shortlisted,)
    # advanced indices around a slice put the shortlisted parameters first
    draws = reference[datasets, :, parameters]  # (shortlisted, s')
    absent[datasets, parameters] = np.isnan(draws).all(axis=-1)
    return absent  # (b, p)
