"""marginals.py defines functions to check how closely the marginal posteriors of a candidate
match those of a reference.

Each metric takes the draws of the candidate and of the reference in b datasets. The draws are on
axis -2 and the parameters on axis -1. The candidate and reference may differ in their number of
draws. The candidate's draws may carry weights (e.g. from importance sampling).
For comparability over parameters, we measure the mean difference and the Wasserstein-1 distance
(W1) in reference standard deviations (SDs).

The formulas below denote the mean μ_{c,r} and SD σ_{c,r} of the {candidate, reference}'s draws.
The candidate's are weighted by its normalized weights (1/s without weights).
For the SD, we use ddof=1, which under weights divides the weighted sum of squares by 1 - Σw².

The metric that detects each difference best (verdicts in experiments/forms):
- mean difference: location (tied with W1)
- sigma ratio: spread
- W1: bulk shape, tails, asymmetry and a stuck chain
Note that the probability integral transform (PIT) distance is never more sensitive than W1,
and no marginal metric detects broken correlations or curved dependence.

contents:
---------
mean_difference   measures the difference in location
sigma_ratio       measures the difference in spread
w1_distance       measures how far the probability mass is off (in reference SDs)
pit_distance      measures how much of the probability mass is off (on the probability scale)
correlation       measures how faithfully the candidate's posterior means follow the reference's
"""

from __future__ import annotations

import numpy as np

from bayesvet.summaries import measure_mean, measure_moments
from bayesvet.utils import (
    correlate,
    find_absent_in_draws,
    normalize_weights,
    refuse_different_shapes,
    split_chunks,
)

# =====================================================================================
# moment metrics
# =====================================================================================


def mean_difference(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's, in reference SDs.
    0 for a candidate centered on the reference, positive for one shifted above it and
    negative for one shifted below it.

    mean difference = (μ_c - μ_r)/σ_r
    """
    refuse_different_shapes(candidate, reference)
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
    1 for a candidate as wide as the reference, above 1 for a wider one and below 1 for a
    narrower one.

    sigma ratio = σ_c/σ_r
    """
    refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    _, candidate_sds = measure_moments(candidate, weights, absent)  # (b, p)
    # an absent parameter's NaN reference SD makes its score NaN
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    return candidate_sds / reference_sds  # (b, p)


# =====================================================================================
# Wasserstein distance
# =====================================================================================


def w1_distance(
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
    refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    w1 = np.full(absent.shape, np.nan)  # (b, p)
    # an absent parameter is never read and keeps its NaN
    datasets, parameters = np.nonzero(~absent)  # (pairs,), (pairs,)
    # without weights, each step is exactly 1/s, so all pairs share one set of intervals;
    # this allows us to calculate W1 over quantile functions, which is more efficient
    if weights is None:
        w1[datasets, parameters] = _measure_quantile_areas(
            candidate, reference, datasets, parameters
        )
    # with weights, the candidate's quantile function has unequal steps for each pair,
    # so we compare the ECDFs over pooled draws instead
    else:
        w1[datasets, parameters] = _measure_ecdf_areas(
            candidate, reference, weights, datasets, parameters
        )
    return w1 / reference_sds  # (b, p)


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
    w1 = np.empty(len(datasets))  # (pairs,)
    # to get the area between both quantile functions, they must be on common intervals
    i_candidate, i_reference, widths = _align_quantile_functions(s_candidate, s_reference)
    for chunk in split_chunks(len(datasets), s_candidate + s_reference):
        pair_datasets = datasets[chunk]  # (chunk,)
        pair_parameters = parameters[chunk]  # (chunk,)
        # sort draws for the quantile functions and ensure they're finite
        candidate_ordered = np.sort(candidate[pair_datasets, :, pair_parameters])  # (chunk, s)
        reference_ordered = np.sort(reference[pair_datasets, :, pair_parameters])  # (chunk, s')
        if not np.all(np.isfinite(candidate_ordered[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        # gather the values for both quantile functions by indexing
        candidate_quantiles = candidate_ordered[:, i_candidate]  # (chunk, u)
        reference_quantiles = reference_ordered[:, i_reference]  # (chunk, u)
        # get Q_c - Q_r on each interval (row by row, so chunking doesn't change W1)
        differences = np.subtract(candidate_quantiles, reference_quantiles, order='C')  # (chunk, u)
        gaps = np.abs(differences, out=differences)  # (chunk, u)
        # finally, get the area of rectangles between both quantile functions
        w1[chunk] = np.einsum('ku,u->k', gaps, widths)
    return w1  # (pairs,)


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


def _measure_ecdf_areas(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray,  # (b, s)
    datasets: np.ndarray,  # (pairs,)
    parameters: np.ndarray,  # (pairs,)
) -> np.ndarray:
    """Returns W1 of each pair of a dataset and a parameter, given weighted candidate draws.
    We calculate it as the area between the ECDFs of the candidate and the reference.

    The ECDF of s draws steps up by 1/s at each draw, while a weighted ECDF steps up by the
    normalized weight of each draw. We partition the real line at the pooled draws, which
    leaves intervals on which both ECDFs are constant. Thus, the area between them reduces
    to a sum of rectangles.
    """
    s_candidate = candidate.shape[1]
    s_reference = reference.shape[1]
    candidate_steps = normalize_weights(weights, candidate.shape[:-1])  # (b, s)
    w1 = np.empty(len(datasets))  # (pairs,)
    for chunk in split_chunks(len(datasets), s_candidate + s_reference):
        pair_datasets = datasets[chunk]  # (chunk,)
        pair_parameters = parameters[chunk]  # (chunk,)
        # pool the draws of both with the steps they add to F_c - F_r
        candidate_draws = candidate[pair_datasets, :, pair_parameters]  # (chunk, s)
        reference_draws = reference[pair_datasets, :, pair_parameters]  # (chunk, s')
        pooled = np.hstack([candidate_draws, reference_draws])  # (chunk, s + s')
        reference_steps = np.full(reference_draws.shape, -1 / s_reference)  # (chunk, s')
        steps = np.hstack([candidate_steps[pair_datasets], reference_steps])  # (chunk, s + s')
        # sort the pooled draws with their steps and ensure they're finite
        order = np.argsort(pooled, axis=1)  # (chunk, s + s')
        pooled_ordered = np.take_along_axis(pooled, order, axis=1)  # (chunk, s + s')
        if not np.all(np.isfinite(pooled_ordered[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        steps_ordered = np.take_along_axis(steps, order, axis=1)  # (chunk, s + s')
        # on each interval, get F_c - F_r as the sum of the steps to its left
        differences = np.cumsum(steps_ordered[:, :-1], axis=1)  # (chunk, s + s' - 1)
        gaps = np.abs(differences, out=differences)  # (chunk, s + s' - 1)
        widths = np.diff(pooled_ordered, axis=1)  # (chunk, s + s' - 1)
        # finally, get the area of rectangles between both ECDFs
        w1[chunk] = np.sum(gaps * widths, axis=1)
    return w1  # (pairs,)


# =====================================================================================
# PIT distance
# =====================================================================================


def pit_distance(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
) -> np.ndarray:
    """The PIT distance between the marginal posteriors of the candidate and the reference.
    It measures how unevenly the reference's draws fall across the candidate's quantiles.
    Unlike W1, it is bounded and unchanged by a monotone transform of the parameter.
    Near 0 for equal marginals, grows with any difference between them (e.g. in location,
    spread or shape) up to 1 for disjoint samples, however far apart.
    Note that it equals the absolute Cliff's delta for a pure shift (Cliff, 1993).

    The PIT distance is twice the area between the ECDF of the PITs and the diagonal.
    PIT distance = 2∫_0^1 |H(u) - u| du, with H the empirical CDF of the PITs.
    The PIT of a reference draw is the share of the candidate's draws below it
    (a tie is counted half). The candidate is optionally weighted if weights are passed.
    In the limit, PIT distance = ∫|F_c(x) - F_r(x)| d(F_c + F_r)(x), with F_{c,r} the marginals'
    distribution functions (i.e. the gap W1 integrates along the parameter, here integrated
    along the probability of both samples).
    """
    refuse_different_shapes(candidate, reference)
    present = ~find_absent_in_draws(reference)  # (b, p)
    # without weights, each step is 1 and we divide by s at the end,
    # so the PITs are exact multiples of 1/(2s)
    if weights is None:
        candidate_steps = np.ones(candidate.shape[:-1])  # (b, s)
        total = float(candidate.shape[1])
    # with weights, each step is the draw's normalized weight, so the steps sum to 1
    else:
        candidate_steps = normalize_weights(weights, candidate.shape[:-1])  # (b, s)
        total = 1.0
    distances = np.full(present.shape, np.nan)  # (b, p)
    # an absent parameter is never read and keeps its NaN
    datasets, parameters = np.nonzero(present)  # (pairs,), (pairs,)
    # we loop, as searchsorted takes one sorted sample at a time
    # (more efficient than sorting the pooled draws of all pairs at once)
    for dataset, parameter in zip(datasets, parameters):
        reference_draws = reference[dataset, :, parameter]  # (s',)
        candidate_draws = candidate[dataset, :, parameter]  # (s,)
        order = np.argsort(candidate_draws)  # (s,)
        candidate_ordered = candidate_draws[order]  # (s,)
        # ensure all draws are finite
        checked = np.concatenate([candidate_ordered[[0, -1]], reference_draws])  # (s' + 2,)
        if not np.all(np.isfinite(checked)):
            raise ValueError('a draw of a present parameter is not finite')
        # get the PITs of the reference's draws in the candidate's draws
        cumulative = np.concatenate([[0.0], np.cumsum(candidate_steps[dataset, order])])  # (s + 1,)
        i_below = np.searchsorted(candidate_ordered, reference_draws, side='left')  # (s',)
        i_at_or_below = np.searchsorted(candidate_ordered, reference_draws, side='right')  # (s',)
        below = cumulative[i_below]  # (s',)
        at_or_below = cumulative[i_at_or_below]  # (s',)
        pits = (below + at_or_below) / 2 / total  # (s',)
        distances[dataset, parameter] = _measure_twice_area(pits)
    return distances  # (b, p)


def _measure_twice_area(
    pits: np.ndarray,  # (s',)
) -> float:
    """Returns the PIT distance as twice the area between the ECDF of the PITs and the diagonal,
    to normalize its range to [0, 1].

    The ECDF of s' PITs is a staircase with height k/s' from the k-th to the (k+1)-th sorted PIT.
    On a step of height c from a to b, the double area between the step and the diagonal is
    ∫_a^b 2|u - c| du = (b - c)|b - c| - (a - c)|a - c|.
    Thus, the area reduces to a sum over the steps.
    """
    # partition [0, 1] at the sorted PITs into the steps of the ECDF
    s_reference = len(pits)
    ordered = np.sort(pits)  # (s',)
    starts = np.concatenate([[0.0], ordered])  # (s' + 1,)
    ends = np.concatenate([ordered, [1.0]])  # (s' + 1,)
    heights = np.arange(s_reference + 1) / s_reference
    # finally, get twice the area between each step and the diagonal
    gaps_at_end = ends - heights  # (s' + 1,)
    gaps_at_start = starts - heights  # (s' + 1,)
    twice_areas = gaps_at_end * np.abs(gaps_at_end) - gaps_at_start * np.abs(gaps_at_start)
    return float(twice_areas.sum())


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
    A parameter in fewer than 2 datasets gets a NaN correlation.

    r = Σ_i (μ_ci - μ̄_c)(μ_ri - μ̄_r) / √(Σ_i (μ_ci - μ̄_c)² Σ_i (μ_ri - μ̄_r)²), with μ_ci and μ_ri
    the means of dataset i. μ̄_c and μ̄_r are means over the N datasets that hold the parameter.
    """
    refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    candidate_means = measure_mean(candidate, weights, absent)  # (b, p)
    reference_means = measure_mean(reference, absent=absent)  # (b, p), NaN where absent
    # an absent parameter's NaN reference mean drops its dataset
    return correlate(candidate_means, reference_means)  # (p,)
