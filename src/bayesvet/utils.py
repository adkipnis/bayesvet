"""utils.py defines the helpers the panels share.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
The mean and standard deviation (SD) take the draws on axis -2 and their weights on axis -1.
A NaN marks a parameter or outcome absent from a dataset.

contents:
---------
split_chunks           splits datasets, rows or columns into chunks of a fixed size
normalize_weights      divides each posterior's weights by their sum
log_normalize_weights  takes the log of each posterior's normalized weights
measure_mean           averages each posterior's draws
measure_moments        measures the mean and SD of each posterior's draws
correlate              returns Pearson's r over the datasets where neither value is NaN
refuse_invalid         raises on a non-finite draw of a present value or an infinite ground truth
refuse_infinite        raises on an infinite ground truth
mask_absent            sets a score to NaN wherever its parameter or outcome is absent
sum_present            sums each dataset's scores over its present outcomes
average_present        averages each dataset's scores over its present outcomes
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

# =====================================================================================
# chunks
# =====================================================================================
# the moments run on chunks of datasets, and the scores that compare, smooth or sum each
# outcome's draws on chunks of outcomes, so that their memory does not grow with the input

# number of values each array of a chunk can hold (8 MB in float64)
CHUNK_VALUES = 2**20


def split_chunks(count: int, size: int) -> list[slice]:
    """Returns the slices that split `count` datasets, rows or columns of `size` values each
    into chunks of at most `CHUNK_VALUES` values. At least one dataset, row or column per slice.
    """
    chunk = max(1, CHUNK_VALUES // size)
    return [slice(start, start + chunk) for start in range(0, count, chunk)]


# =====================================================================================
# weighted draws
# =====================================================================================


def normalize_weights(
    weights: np.ndarray | None,  # (..., s)
    shape: tuple[int, ...],
) -> np.ndarray:
    """Returns the weights divided by their sum over each posterior's s draws, equal weights
    without weights.
    """
    if weights is None:
        return np.full(shape, 1 / shape[-1])  # (..., s)
    if weights.shape != shape:
        raise ValueError(f'the draws need weights of shape {shape}, not {weights.shape}')
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError('a weight is negative or not finite')
    if np.any(np.count_nonzero(weights, axis=-1) < 2):
        raise ValueError("a posterior's weights rest on fewer than 2 draws")
    sums = weights.sum(axis=-1, keepdims=True)  # (..., 1)
    return weights / sums  # (..., s)


def log_normalize_weights(
    weights: np.ndarray | None,  # (..., s)
    shape: tuple[int, ...],
) -> np.ndarray:
    """Returns the log of the weights divided by their sum, -inf for a weight of 0."""
    normalized = normalize_weights(weights, shape)  # (..., s)
    return np.log(normalized, out=np.full(shape, -np.inf), where=normalized > 0)  # (..., s)


def measure_mean(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> np.ndarray:
    """Returns the weighted mean over s draws.
    Raises if a draw of a parameter that is not `absent` is NaN or infinite.
    """
    means, _ = _measure_chunks(draws, weights, absent, spread=False)
    return means  # (..., p)


def measure_moments(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
    absent: np.ndarray | bool = False,  # (..., p)
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the weighted mean and SD over s draws.
    If weights are supplied, the SD divides the weighted sum of squares by 1 - Σw² for normalized w.
    See https://www.gnu.org/software/gsl/doc/html/statistics.html.
    Raises if a draw of a parameter that is not `absent` is NaN or infinite.
    """
    if weights is None and draws.shape[-2] == 1:
        raise ValueError('each posterior holds one draw, which leaves no SD')
    return _measure_chunks(draws, weights, absent, spread=True)  # (..., p), (..., p)


def _measure_chunks(
    draws: np.ndarray,
    weights: np.ndarray | None,
    absent: np.ndarray | bool,
    *,
    spread: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Measures the mean and, if `spread`, the SD on chunks of whole datasets,
    so that the deviations from the mean never take more memory than a chunk.
    """
    if weights is None:
        # weights of 1, as a view that takes no memory
        weights = np.broadcast_to(1.0, draws.shape[:-1])  # (..., s)
    else:
        weights = normalize_weights(weights, draws.shape[:-1])  # (..., s)
    means = np.empty(draws.shape[:-2] + draws.shape[-1:])  # (..., p)
    sds = np.empty(means.shape) if spread else None  # (..., p)
    absent = np.broadcast_to(absent, means.shape)  # (..., p)
    # one posterior without a leading axis is one chunk
    chunks = split_chunks(len(draws), draws[0].size) if draws.ndim > 2 else [slice(None)]
    for chunk in chunks:
        block = draws[chunk]  # (k, ..., s, p)
        block_weights = weights[chunk]  # (k, ..., s)
        # Σw is s without weights, so that a mean of the ranks' shares is an exact k/s, else 1
        totals = block_weights.sum(axis=-1)  # (k, ...)
        sums = np.einsum('...s,...sp->...p', block_weights, block)  # (k, ..., p)
        means[chunk] = sums / totals[..., None]
        # a NaN or infinite draw makes its mean NaN or infinite, also at a weight of 0
        _refuse_non_finite(means[chunk], absent[chunk])
        if not spread:
            continue
        deviations = block - means[chunk][..., None, :]  # (k, ..., s, p)
        squares = np.square(deviations, out=deviations)  # (k, ..., s, p)
        sums_of_squares = np.einsum('...s,...sp->...p', block_weights, squares)  # (k, ..., p)
        # Σw - Σw²/Σw is s - 1 without weights, else 1 - Σw²
        corrections = totals - np.sum(block_weights**2, axis=-1) / totals  # (k, ...)
        sds[chunk] = np.sqrt(sums_of_squares / corrections[..., None])
    return means, sds  # (..., p), (..., p) or None


def _refuse_non_finite(
    sums: np.ndarray,  # (b, p)
    absent: np.ndarray | bool,  # (b, p)
) -> None:
    """Raises if a present parameter's sum or mean over its draws is not finite."""
    if not np.all(np.isfinite(sums) | absent):
        raise ValueError('a draw of a present parameter or outcome is not finite')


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
# absent parameters and outcomes
# =====================================================================================


def refuse_invalid(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
) -> None:
    """Raises if a parameter is present in the `ground_truth` but NaN or infinite in the `draws`.
    Raises if a parameter in the `ground_truth` is infinite. The draws of an absent parameter
    are skipped. It also checks predictive draws against observed outcomes, with outcomes in
    place of parameters.
    """
    # a NaN or infinite draw makes its sum NaN or infinite
    _refuse_non_finite(draws.sum(axis=1), np.isnan(ground_truth))
    refuse_infinite(ground_truth)


def refuse_infinite(
    ground_truth: np.ndarray,  # (b, p)
) -> None:
    """Raises if a parameter in the `ground_truth`, or an outcome, is infinite."""
    if np.any(np.isinf(ground_truth)):
        raise ValueError('a ground truth or outcome is infinite')


def mask_absent(
    scores: np.ndarray,  # (b, p)
    ground_truth: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns scores with NaN for absent parameters or outcomes."""
    return np.where(np.isnan(ground_truth), np.nan, scores)  # (b, p)


def sum_present(
    scores: np.ndarray,  # (b, n)
) -> np.ndarray:
    """Returns each dataset's sum of scores over its present outcomes. NaN if none is present."""
    present = ~np.isnan(scores)  # (b, n)
    sums = np.nansum(scores, axis=1)  # (b,)
    return np.where(present.any(axis=1), sums, np.nan)  # (b,)


def average_present(
    scores: np.ndarray,  # (b, n)
) -> np.ndarray:
    """Returns each dataset's mean score over its present outcomes. NaN if none is present."""
    counts = np.count_nonzero(~np.isnan(scores), axis=1)  # (b,)
    return sum_present(scores) / counts  # (b,)
