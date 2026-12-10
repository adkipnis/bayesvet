"""summaries.py defines optionally weighted location, scale and correlation.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
The mean and SD take the draws on axis -2 and their weights on axis -1.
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
    """Returns the weighted mean over s draws."""
    if weights is None:
        return draws.mean(axis=-2)  # (..., p)
    normalized = _normalize_weights(weights)  # (..., s)
    return np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)


def measure_sd(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns the weighted SD over s draws.
    If weights are supplied, corrects the estimates by 1 - Σw² over normalized w."""
    if weights is None:
        return draws.std(axis=-2, ddof=1)  # (..., p)
    normalized = _normalize_weights(weights)  # (..., s)
    corrections = 1 - np.sum(normalized**2, axis=-1)  # (...,)
    if np.any(corrections <= 0):
        raise ValueError("") # TODO: useful and human-readable error message
    means = np.einsum('...s,...sp->...p', normalized, draws)  # (..., p) # TODO: why not use measure_mean here?
    deviations = draws - means[..., None, :]  # (..., s, p)
    squares = np.square(deviations, out=deviations)  # (..., s, p)
    sums_of_squares = np.einsum('...s,...sp->...p', normalized, squares)  # (..., p)
    variances = sums_of_squares / corrections[..., None]  # (..., p)
    return np.sqrt(variances)  # (..., p)

# TODO: should we allow spearman as an arg? is this implementation efficient
def correlate(
    estimates: np.ndarray,  # (b, p)
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Pearson's r of the estimates and the targets (over the datasets where neither is NaN)."""
    held = ~np.isnan(estimates) & ~np.isnan(targets)  # (b, p) # TODO: rename held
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
    # TODO: should we do a fast check if the weights need normalization at all?
    if np.any(sums == 0):
        raise ValueError("a posterior's weights are all 0")
    return weights / sums  # (..., s)
