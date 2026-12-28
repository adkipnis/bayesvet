"""summaries.py defines the summaries of each posterior: its mean, its standard deviation (SD),
its central credible interval and its contraction from its prior, each optionally weighted.

Each posterior holds s draws and optionally one weight per draw (e.g. from importance sampling).
The summary functions take the draws on axis -2 of `draws` and on axis -1 of `weights`.
An `absent` parameter's draws are not refused, but its summaries are NaN.

contents:
---------
measure_mean         measures the mean of each posterior's draws
measure_moments      measures the mean and SD of each posterior's draws
measure_intervals    measures the central credible interval of each posterior's draws
measure_contraction  measures how much narrower each posterior is than its prior
"""

from __future__ import annotations

import math

import numpy as np
from arviz_stats.base import array_stats

from bayesvet.utils import normalize_weights, refuse_non_finite, split_chunks

# =====================================================================================
# summaries
# =====================================================================================


def measure_mean(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> np.ndarray:
    """Returns the weighted mean over s draws.
    Raises if a draw of a present parameter is NaN or infinite.
    """
    means, _ = _measure_chunks(draws, weights, absent, spread=False)
    return means  # (..., p)


def measure_moments(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the weighted mean and SD over s draws.
    Raises if a draw of a present parameter is NaN or infinite.
    """
    if weights is None and draws.shape[-2] == 1:
        raise ValueError('each posterior holds one draw, which leaves no SD')
    return _measure_chunks(draws, weights, absent, spread=True)  # (..., p), (..., p)


def measure_intervals(
    draws: np.ndarray,  # (..., s, p)
    level: float,
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the lower and upper edge of each posterior's central credible interval, which
    holds the middle share `level` of its draws (or of their weight, if weighted).

    Each interval edge is the smallest draw whose cumulative weight reaches (1 - level)/2 or
    (1 + level)/2, i.e. the quantile of the inverted cumulative distribution function (CDF).

    Raises if a draw of a present parameter is NaN or infinite.
    """
    if weights is not None:
        normalized = normalize_weights(weights, draws.shape[:-1])  # (..., s)
        weights = np.broadcast_to(normalized[..., None], draws.shape)  # (..., s, p)
    lower = np.empty(draws.shape[:-2] + draws.shape[-1:])  # (..., p)
    upper = np.empty(lower.shape)  # (..., p)
    absent = np.broadcast_to(absent, lower.shape)  # (..., p)
    for chunk in _split_datasets(draws):
        block = draws[chunk]  # (chunk, ..., s, p)
        refuse_non_finite(block.sum(axis=-2), absent[chunk])
        block_weights = None if weights is None else weights[chunk]
        # numpy offers weights only for the inverted CDF
        edges = array_stats.eti(
            block, level, axis=-2, method='inverted_cdf', weights=block_weights
        )  # (chunk, ..., p, 2)
        lower[chunk] = edges[..., 0]
        upper[chunk] = edges[..., 1]
    lower = np.where(absent, np.nan, lower)  # (..., p)
    upper = np.where(absent, np.nan, upper)  # (..., p)
    return lower, upper


def measure_contraction(
    draws: np.ndarray,  # (..., s, p)
    prior_variances: np.ndarray,  # (..., p)
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> np.ndarray:
    """Returns the relative reduction in variance from the prior to the posterior
    (Schad et al., 2021). It is 1 for a posterior that collapses to a point, 0 for one as wide as
    the prior and negative for one wider than the prior. Each posterior gets a prior variance of
    its own, since priors may differ across datasets.

    contraction = 1 - σ²/v, with σ the posterior SD and v the prior variance.

    Raises if a draw of a present parameter is NaN or infinite, or if its prior variance is not
    positive and finite.
    """
    # an infinite prior variance (as of a half-Cauchy prior) would give 1 for every posterior
    valid = np.isfinite(prior_variances) & (prior_variances > 0)  # (..., p)
    if not np.all(valid | absent):
        raise ValueError('a prior variance of a present parameter is not positive and finite')
    _, sds = measure_moments(draws, weights, absent)  # (..., p)
    variances = sds**2  # (..., p)
    return 1 - variances / prior_variances  # (..., p)


# =====================================================================================
# shared steps
# =====================================================================================


def _measure_chunks(
    draws: np.ndarray,
    weights: np.ndarray | None,
    absent: np.ndarray | bool,
    *,
    spread: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Measures the mean and, if `spread=True`, the SD on chunks of whole datasets.
    Uses chunking such that the deviations from the mean never take more memory than a chunk.
    If weights are supplied, the SD divides the weighted sum of squares by 1 - Σw²
    for normalized w. See https://www.gnu.org/software/gsl/doc/html/statistics.html.
    """
    # the total weight Σw is 1 after normalization and s without weights,
    # so that the mean of a count is an exact k/s
    if weights is None:
        weights = np.broadcast_to(1.0, draws.shape[:-1])  # (..., s)
        total = float(draws.shape[-2])
    else:
        weights = normalize_weights(weights, draws.shape[:-1])  # (..., s)
        total = 1.0
    means = np.empty(draws.shape[:-2] + draws.shape[-1:])  # (..., p)
    sds = np.empty(means.shape) if spread else None  # (..., p)
    absent = np.broadcast_to(absent, means.shape)  # (..., p)
    for chunk in _split_datasets(draws):
        block = draws[chunk]  # (chunk, ..., s, p)
        block_weights = weights[chunk]  # (chunk, ..., s)
        sums = np.einsum('...s,...sp->...p', block_weights, block)  # (chunk, ..., p)
        block_means = sums / total  # (chunk, ..., p)
        # a NaN or infinite draw makes its mean NaN or infinite, also at a weight of 0
        refuse_non_finite(block_means, absent[chunk])
        # an absent parameter's NaN mean also makes its SD NaN
        means[chunk] = np.where(absent[chunk], np.nan, block_means)
        if not spread:
            continue
        deviations = block - means[chunk][..., None, :]  # (chunk, ..., s, p)
        squares = np.square(deviations, out=deviations)  # (chunk, ..., s, p)
        sums_of_squares = np.einsum('...s,...sp->...p', block_weights, squares)  # (chunk, ..., p)
        # Σw - Σw²/Σw is s - 1 without weights, else 1 - Σw²
        corrections = total - np.sum(block_weights**2, axis=-1) / total  # (chunk, ...)
        sds[chunk] = np.sqrt(sums_of_squares / corrections[..., None])
    return means, sds  # (..., p), (..., p) or None


def _split_datasets(
    draws: np.ndarray,  # (..., s, p)
) -> list[slice]:
    """Returns the slices that split the draws into chunks of whole datasets."""
    if draws.ndim == 2:  # single, unbatched posterior
        return [slice(None)]
    count = len(draws)
    size = math.prod(draws.shape[1:])
    return split_chunks(count, size)
