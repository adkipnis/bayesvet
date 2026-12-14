"""marginals.py defines functions to check how closely the marginal posteriors of a candidate
match those of a reference.

Each metric takes the draws of the candidate and of the reference, with one row per draw and one
column per parameter. The two may differ in their number of draws. For comparability over
parameters, we measure the mean difference and the Wasserstein-1 distance (W1) in reference
standard deviations (SDs).

The formulas below denote the mean μ_{c,r} and SD σ_{c,r} of the {candidate, reference}'s draws.
For the SD, we use ddof=1.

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
    _refuse_different_parameters(candidate, reference)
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
    _refuse_different_parameters(candidate, reference)
    _, candidate_sds = measure_moments(candidate)  # (p,)
    _, reference_sds = measure_moments(reference)  # (p,)
    return candidate_sds / reference_sds  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """W1 (i.e. the earth mover's distance) between the marginal posteriors of the candidate
    and the reference. We return W1/σ_r (i.e. in reference SDs). 0 for equal marginals,
    grows with any difference between them (e.g. in location, spread or shape).
    Note that it equals the absolute mean difference for a pure shift.

    W1 is the area between the ECDFs of the candidate and the reference.
    W1 = ∫|F_c(x) - F_r(x)| dx, with F_{c,r} the empirical CDFs of the draws.
    Equivalently, W1 = ∫_0^1 |Q_c(τ) - Q_r(τ)| dτ, with Q_{c,r} their quantile functions
    (Ramdas et al., 2017, https://arxiv.org/abs/1509.02237).
    """
    _refuse_different_parameters(candidate, reference)
    _, reference_sds = measure_moments(reference)  # (p,)
    s_candidate, _ = candidate.shape
    s_reference, p = reference.shape
    distances = np.empty(p)
    # to get the area between both quantile functions, they must be on common intervals
    i_candidate, i_reference, widths = _align_quantile_functions(s_candidate, s_reference)
    for chunk in split_chunks(p, s_candidate + s_reference):
        # sort draws for the quantile functions and ensure they're finite
        candidate_ordered = _sort_columns(candidate[:, chunk])  # (chunk, s)
        reference_ordered = _sort_columns(reference[:, chunk])  # (chunk, s')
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
    return distances / reference_sds  # (p,)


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


def _sort_columns(
    draws: np.ndarray,  # (s, chunk)
) -> np.ndarray:
    """Returns each column's draws in ascending order as a row."""
    # our copy in C order puts each column's draws side by side, which sorts them faster
    rows = draws.T.copy()  # (chunk, s)
    rows.sort()
    return rows  # (chunk, s)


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
    absent = _find_absent(reference)  # (b, p)
    candidate_means = measure_mean(candidate, weights, absent)  # (b, p)
    reference_means = measure_mean(reference, absent=absent)  # (b, p), NaN where absent
    # an absent parameter's NaN reference mean drops its dataset
    return correlate(candidate_means, reference_means)  # (p,)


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


# =====================================================================================
# shared steps
# =====================================================================================


def _refuse_different_parameters(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if the candidate and the reference hold different numbers of parameters."""
    if candidate.shape[-1] != reference.shape[-1]:
        raise ValueError('the candidate and the reference hold different numbers of parameters')
