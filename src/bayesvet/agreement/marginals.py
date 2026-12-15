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

from bayesvet.utils import (
    correlate,
    find_absent_in_draws,
    measure_mean,
    measure_moments,
    normalize_weights,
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
    W1 = ∫|F_c(x) - F_r(x)| dx, with F_c the weighted ECDF of the candidate's draws and F_r the
    ECDF of the reference's (Ramdas et al., 2017, https://arxiv.org/abs/1509.02237).
    """
    _refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    b, s_candidate, _ = candidate.shape
    s_reference = reference.shape[1]
    # each candidate draw steps F_c - F_r up by its weight, each reference draw down by 1/s'
    candidate_steps = normalize_weights(weights, (b, s_candidate))  # (b, s)
    distances = np.full(absent.shape, np.nan)  # (b, p)
    # an absent parameter's pair of a dataset and a parameter is never read
    datasets, parameters = np.nonzero(~absent)  # (pairs,), (pairs,)
    for chunk in split_chunks(len(datasets), s_candidate + s_reference):
        pair_datasets, pair_parameters = datasets[chunk], parameters[chunk]
        # advanced indices around a slice put the pairs first
        pooled = np.concatenate(
            [
                candidate[pair_datasets, :, pair_parameters],
                reference[pair_datasets, :, pair_parameters],
            ],
            axis=1,
        )  # (chunk, s + s')
        steps = np.concatenate(
            [
                candidate_steps[pair_datasets],
                np.full((len(pair_datasets), s_reference), -1 / s_reference),
            ],
            axis=1,
        )  # (chunk, s + s')
        # sort the pooled draws and carry their steps along
        order = np.argsort(pooled, axis=1)  # (chunk, s + s')
        sorted_draws = np.take_along_axis(pooled, order, axis=1)  # (chunk, s + s')
        # a NaN sorts last, so the ends hold any non-finite draw (the reference's raised above)
        if not np.all(np.isfinite(sorted_draws[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        sorted_steps = np.take_along_axis(steps, order, axis=1)  # (chunk, s + s')
        # F_c - F_r just after each pooled draw, constant up to the next one
        differences = np.cumsum(sorted_steps[:, :-1], axis=1)  # (chunk, s + s' - 1)
        # tied draws leave a gap of 0, so their order in the pool does not matter
        gaps = np.diff(sorted_draws, axis=1)  # (chunk, s + s' - 1)
        distances[pair_datasets, pair_parameters] = np.einsum('kn,kn->k', np.abs(differences), gaps)
    return distances / reference_sds  # (b, p)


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
