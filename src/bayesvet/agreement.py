"""agreement.py defines how a candidate's draws are compared with a reference's draws.

Each metric takes the posterior draws of a candidate method and of a reference method,
one row per draw and one column per parameter.
The two may differ in their number of draws.
Four metrics score each posterior marginal:
- mean difference (a shift in location, normalized by reference SDs)
- sigma ratio (a change in spread, as a ratio of SDs)
- PIT distance (any difference in distribution, on the probability scale)
- Wasserstein-1 distance (any difference in distribution, normalized by reference SDs)
The classifier two-sample test (C2ST) scores the joint posterior.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def meanDifference(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's (normalized by reference SDs)."""
    _refuseNonFinite(candidate, reference)
    difference = candidate.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / _measureSd(reference)  # (p,)


def sigmaRatio(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior SD over the reference's."""
    _refuseNonFinite(candidate, reference)
    return _measureSd(candidate) / _measureSd(reference)  # (p,)


def pitDistance(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """How far the reference draws' probability integral transforms (PITs)
    among the candidate's draws are from uniform, per parameter.
    It is near 0 when the candidate's draws follow the reference's distribution,
    and 1 when the two samples are disjoint.
    """
    _refuseNonFinite(candidate, reference)
    pits = _rankAmong(reference, candidate)  # (s', p)
    p = reference.shape[1]
    # the distance is twice the area between the PITs' distribution function and the diagonal.
    # the function is a staircase: k/s' from the k-th to the (k+1)-th smallest PIT
    ordered = np.sort(pits, axis=0)  # (s', p)
    starts = np.concatenate([np.zeros((1, p)), ordered])  # (s' + 1, p)
    ends = np.concatenate([ordered, np.ones((1, p))])  # (s' + 1, p)
    heights = np.arange(len(reference) + 1)[:, None] / len(reference)  # (s' + 1, 1)
    # on a step of height c from a to b, twice the area between it and the diagonal
    # is G(b - c) - G(a - c) for G(x) = x|x|
    gap_at_end = ends - heights  # (s' + 1, p)
    gap_at_start = starts - heights  # (s' + 1, p)
    twice_areas = gap_at_end * np.abs(gap_at_end) - gap_at_start * np.abs(gap_at_start)
    return twice_areas.sum(axis=0)  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The Wasserstein-1 distance per parameter (normalized by reference SDs)."""
    _refuseNonFinite(candidate, reference)
    p = reference.shape[1]
    distance = np.empty(p)  # (p,)
    for parameter in range(p):
        distance[parameter] = wasserstein_distance(candidate[:, parameter], reference[:, parameter])
    return distance / _measureSd(reference)  # (p,)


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
    # a rank (r - 1/2)/N among the N observed pooled draws, and a missing draw at -1
    ranks = _rankAmong(pooled, pooled)  # (s + s', p)
    ranks[np.isnan(ranks)] = -1.0
    # the forest's seed is drawn before the folds', as TabDGP draws them
    forest = RandomForestClassifier(random_state=int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    scores = cross_val_score(
        forest, ranks, labels, cv=folds, scoring='balanced_accuracy', error_score='raise'
    )
    return float(scores.mean())


# =====================================================================================
# helpers
# =====================================================================================


def _refuseNonFinite(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if a draw is NaN or infinite, since a failed sampler yields no score."""
    for name, sample in (('candidate', candidate), ('reference', reference)):
        if not np.all(np.isfinite(sample)):
            raise ValueError(f'a draw of the {name} is not finite')


def _measureSd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)


def _rankAmong(values: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each value's share of the observed draws below it, per parameter (a tie counts half).
    It is NaN where the value is missing.
    """
    ranks = np.full(values.shape, np.nan)  # (s, p)
    for parameter in range(values.shape[1]):
        ordered = np.sort(draws[~np.isnan(draws[:, parameter]), parameter])
        observed = ~np.isnan(values[:, parameter])
        observed_values = values[observed, parameter]
        below = np.searchsorted(ordered, observed_values, side='left')
        at_or_below = np.searchsorted(ordered, observed_values, side='right')
        ranks[observed, parameter] = (below + at_or_below) / 2 / len(ordered)
    return ranks  # (s, p)
