"""agreement.py defines how a method's draws are compared with a reference's draws.

Each metric takes the method's draws (s, p) and the reference's (s', p), where s and s' may differ.

pipeline:
---------
draws (s, p) and a reference (s', p)
-> refused if a draw is not finite                       _refuseNonFinite
-> W1 per parameter in reference SDs                     wasserstein
-> the reference's SD per parameter, the unit            _measureSd
-> the difference of their means in reference SDs        meanDifference
-> the ratio of their SDs                                sigmaRatio
-> each reference draw's PIT among the method's draws    pitDistance, _rankAmong
-> the area between the PITs' distribution function
   and the diagonal                                      _measureArea
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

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
    """Twice the area between the distribution function of the reference draws' PITs
    and the diagonal, per parameter.
    It is near 0 when the method's draws have the reference's shape,
    and 1 when the two samples are disjoint.
    """
    _refuseNonFinite(draws, reference)
    pits = _rankAmong(reference, draws)  # (s', p)
    return 2 * _measureArea(pits)  # (p,)


def _rankAmong(values: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each value's share of the draws below it, per parameter (a tie counts half)."""
    ranks = np.empty(values.shape)  # (n, p)
    for parameter in range(values.shape[1]):
        ordered = np.sort(draws[:, parameter])
        below = np.searchsorted(ordered, values[:, parameter], side='left')
        at_or_below = np.searchsorted(ordered, values[:, parameter], side='right')
        ranks[:, parameter] = (below + at_or_below) / 2 / len(ordered)
    return ranks  # (n, p)


def _measureArea(pits: np.ndarray) -> np.ndarray:
    """The area between the PITs' distribution function and the diagonal, per parameter."""
    n, p = pits.shape
    # the distribution function is k/n between the k-th and the (k+1)-th smallest PIT,
    # from 0 up to 1
    ordered = np.sort(pits, axis=0)  # (n, p)
    edges = np.concatenate([np.zeros((1, p)), ordered, np.ones((1, p))])  # (n + 2, p)
    levels = np.arange(n + 1)[:, None] / n  # (n + 1, 1)
    # the area between u and a level c from a to b is G(b - c) - G(a - c) for G(x) = x|x|/2
    upper = edges[1:] - levels  # (n + 1, p)
    lower = edges[:-1] - levels  # (n + 1, p)
    return np.sum(upper * np.abs(upper) - lower * np.abs(lower), axis=0) / 2  # (p,)
