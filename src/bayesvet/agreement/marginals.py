"""marginals.py defines functions to check how closely the marginal posteriors of a candidate
match those of a reference.

Each metric takes the draws of the candidate and of the reference in b datasets, with the draws on
axis 1 and the parameters on the last axis. The two may differ in their number of draws.
The candidate's draws may carry weights (e.g. from importance sampling), and the reference's are
unweighted. A parameter whose reference draws are all NaN in a dataset is absent there and scores
NaN, whatever the candidate's draws hold. For comparability over parameters, we measure the mean
difference and the Wasserstein-1 distance (W1) in reference standard deviations (SDs).

The formulas below denote the mean μ_{c,r} and SD σ_{c,r} of the {candidate, reference}'s draws.
The candidate's are weighted by its normalized weights (1/s without weights).
For the SD, we use ddof=1, which under weights divides the weighted sum of squares by 1 - Σw².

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

import numpy as np
from scipy.stats import wasserstein_distance

from bayesvet.utils import (
    correlate,
    find_absent_in_draws,
    measure_mean,
    measure_moments,
    split_chunks,
)

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def mean_difference(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's, in reference SDs.
    It is 0 for a candidate centered on the reference, positive for one shifted above it and
    negative for one shifted below it.

    mean difference = (μ_c - μ_r)/σ_r
    """
    _refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    candidate_means = measure_mean(candidate, weights, absent)  # (b, p)
    # an absent parameter's NaN reference moments make its score NaN
    reference_means, reference_sds = measure_moments(reference, absent=absent)  # (b, p), (b, p)
    difference = candidate_means - reference_means  # (b, p)
    return difference / reference_sds  # (b, p)


def sigma_ratio(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """The candidate's posterior SD over the reference's.
    It is 1 for a candidate as wide as the reference, above 1 for a wider one and below 1 for a
    narrower one.

    sigma ratio = σ_c/σ_r
    """
    _refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    _, candidate_sds = measure_moments(candidate, weights, absent)  # (b, p)
    # an absent parameter's NaN reference SD makes its score NaN
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    return candidate_sds / reference_sds  # (b, p)


def wasserstein(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """W1 (i.e. the earth mover's distance) between the marginal posteriors of the candidate
    and the reference. We return W1/σ_r (i.e. in reference SDs). 0 for equal marginals,
    grows with any difference between them (e.g. in location, spread or shape).
    Note that it equals the absolute mean difference for a pure shift.

    W1 is the area between the ECDFs of the candidate and the reference.
    W1 = ∫|F_c(x) - F_r(x)| dx, with F_{c,r} the empirical CDFs of the draws, the candidate's
    weighted by its normalized weights.
    Equivalently, W1 = ∫_0^1 |Q_c(τ) - Q_r(τ)| dτ, with Q_{c,r} their quantile functions
    (Ramdas et al., 2017, https://arxiv.org/abs/1509.02237).
    """
    _refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    distances = np.full(absent.shape, np.nan)  # (b, p)
    # an absent parameter's pair of a dataset and a parameter is never read
    datasets, parameters = np.nonzero(~absent)  # (pairs,), (pairs,)
    # the weights move the candidate's quantile levels apart in each pair, so only unweighted
    # draws share one grid of levels
    if weights is None:
        distances[datasets, parameters] = _measure_quantile_areas(
            candidate, reference, datasets, parameters
        )
    else:
        distances[datasets, parameters] = _measure_weighted_areas(
            candidate, reference, weights, absent, datasets, parameters
        )
    return distances / reference_sds  # (b, p)


def _measure_quantile_areas(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    datasets: np.ndarray,  # (pairs,)
    parameters: np.ndarray,  # (pairs,)
) -> np.ndarray:
    """Returns W1 of each pair of a dataset and a parameter as the area between the quantile
    functions of the candidate and the reference.
    """
    s_candidate = candidate.shape[1]
    s_reference = reference.shape[1]
    distances = np.empty(len(datasets))  # (pairs,)
    # to get the area between both quantile functions, they must be on common intervals
    i_candidate, i_reference, widths = _align_quantile_functions(s_candidate, s_reference)
    for chunk in split_chunks(len(datasets), s_candidate + s_reference):
        pair_datasets, pair_parameters = datasets[chunk], parameters[chunk]
        # sort draws for the quantile functions and ensure they're finite
        candidate_ordered = _sort_pairs(candidate, pair_datasets, pair_parameters)  # (chunk, s)
        reference_ordered = _sort_pairs(reference, pair_datasets, pair_parameters)  # (chunk, s')
        if not np.all(np.isfinite(candidate_ordered[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        # gather the values for both quantile functions by indexing
        candidate_quantiles = candidate_ordered[:, i_candidate]  # (chunk, u)
        reference_quantiles = reference_ordered[:, i_reference]  # (chunk, u)
        # get Q_c - Q_r on each interval (row by row, so chunking doesn't change W1)
        differences = np.subtract(candidate_quantiles, reference_quantiles, order='C')  # (chunk, u)
        gaps = np.abs(differences, out=differences)  # (chunk, u)
        # finally, get the area of rectangles between both quantile functions
        distances[chunk] = np.einsum('ku,u->k', gaps, widths)
    return distances  # (pairs,)


def _align_quantile_functions(
    s_candidate: int, s_reference: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """We want to calculate the exact area between both quantile functions for W1.
    This function aligns the quantile functions of the candidate and the reference to be defined
    on a common set of intervals. Per common interval, we return the index of the corresponding
    draw of each quantile function, as well as the width of that interval.

    The quantile function of s sorted draws maps the probability levels in ((i - 1)/s, i/s] to
    the i-th draw. We partition [0, 1] at the levels i/s and j/s' of the candidate's and the
    reference's quantile functions, which leaves the minimal set of intervals on which both are
    constant. Thus, the area between them reduces to a sum of rectangles.
    """
    # we first need to partition [0, 1] into s·s' equal units
    # a candidate bin of width 1/s then has to span s' units on [0, 1]
    candidate_levels = np.arange(1, s_candidate + 1) * s_reference  # (s,)
    reference_levels = np.arange(1, s_reference + 1) * s_candidate  # (s',)
    # the probability levels are thus whole units
    # now take the u unique levels at which either of the quantile functions has a step
    common_levels = np.union1d(candidate_levels, reference_levels)  # (u,)
    # from the common levels we can recover the corresponding indices exactly
    # - 1 makes a level that ends a bin stay in that bin
    i_candidate = (common_levels - 1) // s_reference  # (u,)
    i_reference = (common_levels - 1) // s_candidate  # (u,)
    # the interval widths are simply the normalized deltas between the levels
    widths = np.diff(common_levels, prepend=0) / (s_candidate * s_reference)  # (u,)
    return i_candidate, i_reference, widths  # (u,) each


def _sort_pairs(
    draws: np.ndarray,  # (b, s, p)
    datasets: np.ndarray,  # (chunk,)
    parameters: np.ndarray,  # (chunk,)
) -> np.ndarray:
    """Returns each pair's draws in ascending order as a row."""
    # advanced indices around a slice put the pairs first, in a copy of their own
    rows = draws[datasets, :, parameters]  # (chunk, s)
    rows.sort()
    return rows  # (chunk, s)


def _measure_weighted_areas(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray,  # (b, s)
    absent: np.ndarray,  # (b, p)
    datasets: np.ndarray,  # (pairs,)
    parameters: np.ndarray,  # (pairs,)
) -> np.ndarray:
    """Returns W1 of each pair of a dataset and a parameter through scipy's
    `wasserstein_distance`, with the candidate's distribution function weighted.
    """
    # the mean refuses a non-finite draw of a present parameter and invalid weights,
    # which scipy would score or refuse otherwise
    measure_mean(candidate, weights, absent)
    distances = np.empty(len(datasets))  # (pairs,)
    for pair, (dataset, parameter) in enumerate(zip(datasets, parameters, strict=True)):
        distances[pair] = wasserstein_distance(
            candidate[dataset, :, parameter],
            reference[dataset, :, parameter],
            u_weights=weights[dataset],
        )
    return distances  # (pairs,)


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

    r = Σ_i (μ_ci - μ̄_c)(μ_ri - μ̄_r) / √(Σ_i (μ_ci - μ̄_c)² Σ_i (μ_ri - μ̄_r)²), with μ_ci and μ_ri
    the means of dataset i. The candidate's means are weighted by the normalized weights w_s
    (1/s without weights). μ̄_c and μ̄_r are their means over the N datasets that hold the parameter.
    """
    absent = find_absent_in_draws(reference)  # (b, p)
    candidate_means = measure_mean(candidate, weights, absent)  # (b, p)
    reference_means = measure_mean(reference, absent=absent)  # (b, p), NaN where absent
    # an absent parameter's NaN reference mean drops its dataset
    return correlate(candidate_means, reference_means)  # (p,)


# =====================================================================================
# shared steps
# =====================================================================================


def _refuse_different_shapes(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if the candidate and the reference hold different numbers of datasets or
    parameters, which numpy would broadcast against each other.
    """
    if candidate.shape[0] != reference.shape[0]:
        raise ValueError('the candidate and the reference hold different numbers of datasets')
    if candidate.shape[-1] != reference.shape[-1]:
        raise ValueError('the candidate and the reference hold different numbers of parameters')
