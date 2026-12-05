"""agreement.py defines how a candidate's draws are compared with a reference's draws.

Each metric takes the posterior draws of a candidate method and of a reference method,
one row per draw and one column per parameter.
The two may differ in their number of draws.
Three metrics score each posterior marginal:
- mean difference (a shift in location, normalized by reference SDs)
- sigma ratio (the ratio between the candidate and reference SDs)
- Wasserstein-1 distance (any difference in distribution, normalized by reference SDs)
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


def _refuseNonFinite(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if a draw is NaN or infinite, since a failed sampler yields no score."""
    for name, sample in (('candidate', candidate), ('reference', reference)):
        if not np.all(np.isfinite(sample)):
            raise ValueError(f'a draw of the {name} is not finite')


def _measureSd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)
