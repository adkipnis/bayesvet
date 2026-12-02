"""agreement.py defines how a method's draws are compared with a reference's draws.

Each metric takes the method's draws and the reference's, whose counts may differ.
Four metrics score each parameter alone and refuse a draw that is not finite:
W1 and the mean difference in reference SDs, the sigma ratio and the PIT distance.
C2ST scores all parameters jointly and ranks a missing draw below every observed one.
The PIT distance and C2ST share one rank, in which a tie counts half.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def wasserstein(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The Wasserstein-1 distance per parameter, in reference SDs."""
    _refuseNonFinite(draws, reference)
    p = reference.shape[1]
    distance = np.empty(p)  # (p,)
    for parameter in range(p):
        distance[parameter] = wasserstein_distance(draws[:, parameter], reference[:, parameter])
    return distance / _measureSd(reference)  # (p,)


def _refuseNonFinite(draws: np.ndarray, reference: np.ndarray) -> None:
    """Raises if a draw is NaN or infinite, since a failed sampler yields no score."""
    for name, sample in (('method', draws), ('reference', reference)):
        if not np.all(np.isfinite(sample)):
            raise ValueError(f'a draw of the {name} is not finite')


def _measureSd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)


def meanDifference(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The method's posterior mean minus the reference's, in reference SDs."""
    _refuseNonFinite(draws, reference)
    difference = draws.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / _measureSd(reference)  # (p,)


def sigmaRatio(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The method's posterior SD over the reference's."""
    _refuseNonFinite(draws, reference)
    return _measureSd(draws) / _measureSd(reference)  # (p,)


def pitDistance(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Twice the area between the distribution function of the reference draws'
    probability integral transforms (PITs) and the diagonal, per parameter.
    It is near 0 when the method's draws follow the reference's distribution,
    and 1 when the two samples are disjoint.
    """
    _refuseNonFinite(draws, reference)
    pits = _rankAmong(reference, draws)  # (s', p)
    p = reference.shape[1]
    # the distribution function is k/s' between the k-th and the (k+1)-th smallest PIT,
    # from 0 up to 1
    ordered = np.sort(pits, axis=0)  # (s', p)
    edges = np.concatenate([np.zeros((1, p)), ordered, np.ones((1, p))])  # (s' + 2, p)
    levels = np.arange(len(reference) + 1)[:, None] / len(reference)  # (s' + 1, 1)
    # twice the area between u and a level c from a to b is G(b - c) - G(a - c) for G(x) = x|x|
    upper = edges[1:] - levels  # (s' + 1, p)
    lower = edges[:-1] - levels  # (s' + 1, p)
    return np.sum(upper * np.abs(upper) - lower * np.abs(lower), axis=0)  # (p,)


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


# =====================================================================================
# the joint metric
# =====================================================================================


def c2st(draws: np.ndarray, reference: np.ndarray, rng: np.random.Generator) -> float:
    """The classifier two-sample test (C2ST), a random forest's balanced accuracy
    at telling the method's draws from the reference's over five stratified folds,
    each parameter ranked over both samples and a missing draw ranked below every observed one.
    It follows TabDGP's fidelity.c2st
    (https://github.com/adkipnis/tabdgp/blob/24adc6b/src/tabdgp/fidelity.py).
    Unlike sbi's c2st (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py),
    it ranks instead of z-scoring, stratifies the folds and balances the accuracy,
    so chance stays at 0.5 at unequal sizes.
    """
    pooled = np.concatenate([draws, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(draws), len(reference)])  # (s + s',)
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
