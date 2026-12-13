"""marginals.py defines functions to check how closely the marginal posteriors of a candidate
match those of a reference.

Each metric takes the draws of the candidate and of the reference, with one row per draw and one
column per parameter. The two may differ in their number of draws. For comparability over
parameters, we measure the mean difference and the Wasserstein-1 distance (W1) in reference
standard deviations (SDs).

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

from bayesvet.utils import correlate, measure_mean, measure_sd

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
    """
    _refuse_non_finite(candidate, reference)
    difference = measure_mean(candidate) - measure_mean(reference)  # (p,)
    return difference / measure_sd(reference)  # (p,)


def sigma_ratio(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior SD over the reference's.
    It is 1 for a candidate as wide as the reference, above 1 for a wider one and below 1 for a
    narrower one.
    """
    _refuse_non_finite(candidate, reference)
    return measure_sd(candidate) / measure_sd(reference)  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """W1 (i.e. the earth mover's distance) between the marginal posteriors of the candidate and
    the reference, in reference SDs.
    It is 0 for equal marginals and grows with any difference between them (e.g. in location,
    spread or shape). Note that it equals the absolute mean difference for a pure shift.
    """
    _refuse_non_finite(candidate, reference)
    # one distance per parameter, between the columns of the two samples
    distances = [wasserstein_distance(c, r) for c, r in zip(candidate.T, reference.T, strict=True)]
    return np.array(distances) / measure_sd(reference)  # (p,)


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
    """
    absent = np.all(np.isnan(reference), axis=1)  # (b, p)
    _refuse_non_finite(candidate, reference, absent)
    candidate_means = measure_mean(candidate, weights)  # (b, p)
    reference_means = measure_mean(reference)  # (b, p), NaN where absent
    # an absent parameter's NaN reference mean drops its dataset
    return correlate(candidate_means, reference_means)  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _refuse_non_finite(
    candidate: np.ndarray,  # (s, p) or (b, s, p)
    reference: np.ndarray,  # (s', p) or (b, s', p)
    absent: np.ndarray | bool = False,  # (p,) or (b, p)
) -> None:
    """Raises if a draw of a present parameter is NaN or infinite, since a failed sampler
    yields no score. The draws of an absent parameter are not read.
    """
    for name, sample in (('candidate', candidate), ('reference', reference)):
        # whether all of a sample's draws of a parameter are finite
        finite = np.isfinite(sample).all(axis=-2)  # (p,) or (b, p)
        if not np.all(finite | absent):
            raise ValueError(f'a draw of the {name} is not finite')
