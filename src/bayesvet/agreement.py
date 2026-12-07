"""agreement.py defines how a candidate's draws are compared with a reference's draws.

Each metric takes the posterior draws of a candidate method and of a reference method,
one row per draw and one column per parameter.
The two may differ in their number of draws.
Four metrics score each posterior marginal:
- mean difference (a shift in location, normalized by reference SDs)
- sigma ratio (the ratio between the candidate and reference SDs)
- Wasserstein-1 distance (any difference in distribution, normalized by reference SDs)
- PIT distance (any difference in distribution, on the probability scale)
The Wasserstein-1 and PIT distances both integrate the gap between the distribution functions,
the first along the parameter and the second along the probability of both samples.
So the PIT distance is bounded, symmetric up to ties and unchanged by a monotone transform,
but it stops growing once the samples are disjoint.
The classifier two-sample test (C2ST) scores the joint posterior.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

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


def pitDistance(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Ranks the reference draws among the candidate draws,
    which yields their probability integral transforms (PITs).
    They are uniform if the candidate's draws follow the reference's distribution.
    This metric compares the empirical distribution of PITs against the uniform distribution
    (near 0 if equal, 1 if disjoint).
    """
    _refuse_non_finite(candidate, reference)
    pits = _rankAmong(reference, candidate)  # (s', p)
    p = reference.shape[1]
    # the distance is twice the area between the PITs' distribution function and the diagonal.
    # the function is a staircase: k/s' from the k-th to the (k+1)-th smallest PIT
    ordered = np.sort(pits, axis=0)  # (s', p)
    starts = np.concatenate([np.zeros((1, p)), ordered])  # (s' + 1, p)
    ends = np.concatenate([ordered, np.ones((1, p))])  # (s' + 1, p)
    heights = np.arange(len(reference) + 1)[:, None] / len(reference)  # (s' + 1, 1)
    gap_at_end = ends - heights  # (s' + 1, p)
    gap_at_start = starts - heights  # (s' + 1, p)
    # twice the area between a step of height c from a to b and the diagonal
    # is the integral of 2|u - c| from a to b: (b - c)|b - c| - (a - c)|a - c|
    twice_areas = gap_at_end * np.abs(gap_at_end) - gap_at_start * np.abs(gap_at_start)
    return twice_areas.sum(axis=0)  # (p,)


# =====================================================================================
# the joint metric
# =====================================================================================


def c2st(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
) -> float:
    """Trains a random forest classifier to tell the candidate's draws from the reference's
    and returns its balanced accuracy over five stratified folds.
    Unlike sbi's c2st (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py),
    it balances the accuracy (chance is 0.5 at unequal sizes) and uses ranks instead of z-scoring.
    A missing draw is ranked below every observed one.
    """
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(candidate), len(reference)])  # (s + s',)
    # each draw's rank r among the N observed draws of its parameter, ties averaged,
    # as (r - 1/2)/N, and a missing draw at -1
    ranks = rankdata(pooled, axis=0, nan_policy='omit')  # (s + s', p)
    observed = np.sum(~np.isnan(pooled), axis=0)  # (p,)
    features = (ranks - 0.5) / observed  # (s + s', p)
    features[np.isnan(features)] = -1.0
    forest = RandomForestClassifier(random_state=int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    scores = cross_val_score(
        forest, features, labels, cv=folds, scoring='balanced_accuracy', error_score='raise'
    )
    return float(scores.mean())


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


def _rankAmong(values: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each value's share of the observed draws below it, separately per parameter.
    A tie counts as half. It is NaN where the value is missing.
    """
    normalized_ranks = np.full(values.shape, np.nan)  # (s, p)
    p = values.shape[1]
    for parameter in range(p):
        mask_v = ~np.isnan(values[:, parameter])
        mask_d = ~np.isnan(draws[:, parameter])
        observed_values = values[mask_v, parameter]
        ordered_draws = np.sort(draws[mask_d, parameter])
        below = np.searchsorted(ordered_draws, observed_values, side='left')
        at_or_below = np.searchsorted(ordered_draws, observed_values, side='right')
        ranks = (below + at_or_below) / 2
        normalized_ranks[mask_v, parameter] = ranks / len(ordered_draws)
    return normalized_ranks  # (s, p)
