"""marginals.py defines how a candidate's draws are compared with a reference's draws, one
parameter at a time.

Each metric takes the posterior draws of a candidate method and of a reference method,
one row per draw and one column per parameter.
The two may differ in their number of draws.
Three metrics score each posterior marginal:
- mean difference (a shift in location, normalized by reference SDs)
- sigma ratio (the ratio between the candidate and reference SDs)
- Wasserstein-1 distance or W1 (any difference in distribution, normalized by reference SDs)
Across datasets, the correlation scores whether the candidate's posterior means track the
reference's.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

from bayesvet import utils

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def mean_difference(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's (normalized by reference SDs)."""
    _refuse_non_finite(candidate, reference)
    difference = candidate.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / _measure_sd(reference)  # (p,)


def sigma_ratio(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior SD over the reference's."""
    _refuse_non_finite(candidate, reference)
    return _measure_sd(candidate) / _measure_sd(reference)  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The Wasserstein-1 distance per parameter (normalized by reference SDs)."""
    _refuse_non_finite(candidate, reference)
    p = reference.shape[1]
    distance = np.empty(p)  # (p,)
    for parameter in range(p):
        distance[parameter] = wasserstein_distance(candidate[:, parameter], reference[:, parameter])
    return distance / _measure_sd(reference)  # (p,)


# =====================================================================================
# the metric across datasets
# =====================================================================================


def correlation(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
) -> np.ndarray:
    """Pearson's r of the candidate's posterior means and the reference's across datasets.
    It is 1 when the candidate's means order and space the datasets as the reference's do,
    whatever their shift or scale.
    A parameter whose reference draws in a dataset are all NaN is absent there,
    and that dataset drops out of its correlation.
    """
    held = ~np.all(np.isnan(reference), axis=1)  # (b, p)
    # a failed sampler yields no score, but the draws of an absent parameter are not read
    for name, sample in (('candidate', candidate), ('reference', reference)):
        finite = np.isfinite(sample).all(axis=1)  # (b, p)
        if not np.all(finite | ~held):
            raise ValueError(f'a draw of the {name} is not finite')
    candidate_means = utils.measure_mean(candidate)  # (b, p)
    reference_means = utils.measure_mean(reference)  # (b, p), NaN where absent
    return utils.correlate(candidate_means, reference_means)  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _refuse_non_finite(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if a draw is NaN or infinite, since a failed sampler yields no score."""
    for name, sample in (('candidate', candidate), ('reference', reference)):
        if not np.all(np.isfinite(sample)):
            raise ValueError(f'a draw of the {name} is not finite')


def _measure_sd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)
