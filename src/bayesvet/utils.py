"""utils.py defines the helpers the panels share: optionally weighted location, scale and
correlation.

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
    normalized = _normalize_weights(weights, draws.shape[:-1])  # (..., s)
    return np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)


def measure_sd(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns the weighted SD over s draws.
    If weights are supplied, divides the weighted sum of squares by 1 - Σw² for normalized w.
    See https://www.gnu.org/software/gsl/doc/html/statistics.html.
    """
    if weights is None:
        if draws.shape[-2] == 1:
            raise ValueError('each posterior holds one draw, which leaves no SD')
        return draws.std(axis=-2, ddof=1)  # (..., p)
    normalized = _normalize_weights(weights, draws.shape[:-1])  # (..., s)
    means = np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)
    deviations = draws - means[..., None, :]  # (..., s, p)
    squares = np.square(deviations, out=deviations)  # (..., s, p)
    sums_of_squares = np.einsum('...s,...sp->...p', normalized, squares)  # (..., p)
    corrections = 1 - np.sum(normalized**2, axis=-1)  # (...,)
    variances = sums_of_squares / corrections[..., None]  # (..., p)
    return np.sqrt(variances)  # (..., p)


def correlate(
    estimates: np.ndarray,  # (b, p)
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Pearson's r of the estimates and the targets (over the datasets where neither is NaN)."""
    present = ~np.isnan(estimates) & ~np.isnan(targets)  # (b, p)
    correlations = np.empty(estimates.shape[1])  # (p,)
    for parameter in range(estimates.shape[1]):
        rows = present[:, parameter]
        result = pearsonr(estimates[rows, parameter], targets[rows, parameter])
        correlations[parameter] = result.statistic
    return correlations  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _normalize_weights(weights: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if weights.shape != shape:
        raise ValueError(f'the draws need weights of shape {shape}, not {weights.shape}')
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError('a weight is negative or not finite')
    if np.any(np.count_nonzero(weights, axis=-1) < 2):
        raise ValueError("a posterior's weights rest on fewer than 2 draws")
    sums = weights.sum(axis=-1, keepdims=True)  # (..., 1)
    return weights / sums  # (..., s)
