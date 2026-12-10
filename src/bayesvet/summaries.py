"""summaries.py defines optionally weighted location, scale and correlation.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
The mean and SD take the draws on axis -2 and their weights on axis -1, so any leading axes
pass through (e.g. (b, m, s, p) draws of m groups with (b, m, s) weights).
- measure mean (over draws, per dataset and parameter)
- measure SD (over draws, per dataset and parameter)
- correlate (Pearson's r over datasets, per parameter)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr


def measure_mean(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    if weights is None:
        return draws.mean(axis=-2)  # (..., p)
    normalized = _normalize_weights(weights)  # (..., s)
    return np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)


def measure_sd(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Each posterior's weighted SD (the SD with ddof=1 for equal weights)."""
    if weights is None:
        if draws.shape[-2] == 1:
            raise ValueError('a posterior of one draw has no SD')
        return draws.std(axis=-2, ddof=1)  # (..., p)
    normalized = _normalize_weights(weights)  # (..., s)
    # the weighted sum of squares over 1 - Σw² for normalized weights w, as the GNU Scientific
    # Library's weighted variance (https://www.gnu.org/software/gsl/doc/html/statistics.html)
    corrections = 1 - np.sum(normalized**2, axis=-1)  # (...,)
    if np.any(corrections <= 0):
        raise ValueError("a posterior's weights rest on one draw, which has no SD")
    means = np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)
    deviations = draws - means[..., None, :]  # (..., s, p)
    # squared in place, which saves an array the size of the draws
    squares = np.square(deviations, out=deviations)  # (..., s, p)
    sums_of_squares = np.einsum('...s,...sp->...p', normalized, squares)  # (..., p)
    variances = sums_of_squares / corrections[..., None]  # (..., p)
    return np.sqrt(variances)  # (..., p)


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


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError('a weight is negative or not finite')
    sums = weights.sum(axis=-1, keepdims=True)  # (..., 1)
    if np.any(sums == 0):
        raise ValueError("a posterior's weights are all 0")
    return weights / sums  # (..., s)
