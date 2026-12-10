"""summaries.py defines optionally weighted location, scale and correlation.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
- measure mean (over draws, per dataset and parameter)
- measure SD (over draws, per dataset and parameter)
- correlate (Pearson's r over datasets, per parameter)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr


def measure_mean(
    draws: np.ndarray,  # (b, s, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    normalized = _normalize_weights(weights, draws.shape[:2])  # (b, s)
    return np.einsum('bs,bsp->bp', normalized, draws)  # (b, p)


def measure_sd(
    draws: np.ndarray,  # (b, s, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """Each posterior's weighted SD (the SD with ddof=1 for equal weights)."""
    normalized = _normalize_weights(weights, draws.shape[:2])  # (b, s)
    # the weighted sum of squares over 1 - Σw² for normalized weights w, as the GNU Scientific
    # Library's weighted variance (https://www.gnu.org/software/gsl/doc/html/statistics.html)
    corrections = 1 - np.sum(normalized**2, axis=1)  # (b,)
    if np.any(corrections <= 0):
        raise ValueError("a posterior's weights rest on one draw, which has no SD")
    means = np.einsum('bs,bsp->bp', normalized, draws)  # (b, p)
    deviations = draws - means[:, None, :]  # (b, s, p)
    # squared in place, which saves an array the size of the draws
    squares = np.square(deviations, out=deviations)  # (b, s, p)
    variances = np.einsum('bs,bsp->bp', normalized, squares) / corrections[:, None]  # (b, p)
    return np.sqrt(variances)  # (b, p)


def correlate(
    estimates: np.ndarray,  # (b, p)
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Pearson's r of the estimates and the targets (over the datasets where neither is NaN)."""
    held = ~np.isnan(estimates) & ~np.isnan(targets)  # (b, p)
    correlations = np.empty(estimates.shape[1])  # (p,)
    for parameter in range(estimates.shape[1]):
        rows = held[:, parameter]
        result = pearsonr(estimates[rows, parameter], targets[rows, parameter])
        correlations[parameter] = result.statistic
    return correlations  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _normalize_weights(weights: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if weights is None:
        return np.full(shape, 1 / shape[1])  # (b, s)
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError('a weight is negative or not finite')
    sums = weights.sum(axis=1, keepdims=True)  # (b, 1)
    if np.any(sums == 0):
        raise ValueError("a posterior's weights are all 0")
    return weights / sums  # (b, s)
