"""agreement.py defines how a method's draws are compared with a reference's draws.

Each metric takes the method's draws (s, p) and the reference's (s', p), where s and s' may differ.

pipeline:
---------
draws (s, p) and a reference (s', p)
-> W1 per parameter in reference SDs                  wasserstein
-> the reference's SD per parameter, the unit         _measureSd
-> the difference of their means in reference SDs     meanDifference
-> the ratio of their SDs                             sigmaRatio
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def wasserstein(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The Wasserstein-1 distance per parameter, in reference SDs."""
    p = reference.shape[1]
    distance = np.empty(p)  # (p,)
    for parameter in range(p):
        distance[parameter] = wasserstein_distance(draws[:, parameter], reference[:, parameter])
    return distance / _measureSd(reference)  # (p,)


def _measureSd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)


def meanDifference(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The method's posterior mean minus the reference's, in reference SDs."""
    difference = draws.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / _measureSd(reference)  # (p,)


def sigmaRatio(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The method's posterior SD over the reference's."""
    return _measureSd(draws) / _measureSd(reference)  # (p,)
