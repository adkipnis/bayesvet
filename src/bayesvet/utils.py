"""utils.py defines the helpers the panels share.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
The mean and standard deviation (SD) take the draws on axis -2 and their weights on axis -1.
A NaN ground truth marks a parameter absent from a dataset, and a NaN outcome an outcome absent
from it.

contents:
---------
normalize_weights      divides each posterior's weights by their sum
log_normalize_weights  takes the log of each posterior's normalized weights
measure_mean           averages each posterior's draws
measure_sd             measures the SD of each posterior's draws
correlate              returns Pearson's r over the datasets where neither value is NaN
refuse_invalid         raises on a non-finite draw of a present value or an infinite ground truth
mask_absent            sets a score to NaN wherever its parameter or outcome is absent
average_present        averages each dataset's scores over its present outcomes
split_chunks           splits rows or columns of s draws into chunks of a fixed size
log_sum_exp            sums exponentials over the draws on a log scale
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

# =====================================================================================
# weighted draws
# =====================================================================================


def normalize_weights(weights: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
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


def log_normalize_weights(weights: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    """Returns the log of the weights divided by their sum, -inf for a weight of 0."""
    normalized = normalize_weights(weights, shape)  # (..., s)
    # a weight of 0 enters as -inf, without a warning
    return np.log(normalized, out=np.full(shape, -np.inf), where=normalized > 0)  # (..., s)


def measure_mean(
    draws: np.ndarray,  # (..., s, p)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns the weighted mean over s draws."""
    if weights is None:
        return draws.mean(axis=-2)  # (..., p)
    normalized = normalize_weights(weights, draws.shape[:-1])  # (..., s)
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
    normalized = normalize_weights(weights, draws.shape[:-1])  # (..., s)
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
# the ground truth
# =====================================================================================


def refuse_invalid(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
) -> None:
    """Raises if a draw of a present parameter is NaN or infinite or a ground truth is infinite,
    since a failed sampler yields no score.
    The draws of an absent parameter are not read.
    Predictive draws and their outcomes take the place of the draws and the ground truth, with n
    outcomes in place of p parameters.
    """
    # whether all of a posterior's draws of a parameter are finite: a NaN or an infinite draw
    # makes its largest or its smallest draw not finite
    finite = np.isfinite(draws.max(axis=1)) & np.isfinite(draws.min(axis=1))  # (b, p)
    if not np.all(finite | np.isnan(ground_truth)):
        raise ValueError('a draw of a present parameter or outcome is not finite')
    if np.any(np.isinf(ground_truth)):
        raise ValueError('a ground truth or outcome is infinite')


def mask_absent(
    scores: np.ndarray,  # (b, p)
    ground_truth: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns the scores, NaN wherever a parameter is absent.
    Outcomes take the place of the ground truth, NaN wherever an outcome is absent.
    """
    return np.where(np.isnan(ground_truth), np.nan, scores)  # (b, p)


def average_present(
    scores: np.ndarray,  # (b, n)
) -> np.ndarray:
    """Returns each dataset's mean score over its present outcomes, NaN for a dataset without
    one.
    """
    counts = np.count_nonzero(~np.isnan(scores), axis=1)  # (b,)
    sums = np.nansum(scores, axis=1)  # (b,)
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)  # (b,)


# =====================================================================================
# chunks of outcomes
# =====================================================================================
# the scores that compare, smooth or sum each outcome's draws run on chunks of outcomes, so that
# their memory does not grow with the input

# the values each array of a chunk holds, 8 MB in float64
CHUNK_VALUES = 2**20


def split_chunks(count: int, draws: int) -> list[slice]:
    """Returns the slices that split `count` rows or columns of s draws each into chunks of at
    most `CHUNK_VALUES` values, at least one row or column each.
    """
    size = max(1, CHUNK_VALUES // draws)
    return [slice(start, start + size) for start in range(0, count, size)]


def log_sum_exp(
    values: np.ndarray,  # (..., s, k)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) over the s draws on axis -2, or log Σ_s exp(x_s) without
    weights, on chunks of the k columns. A draw of weight 0 drops out, whatever its value.
    It follows the steps of PyTorch's logsumexp, which shifts the values by their largest, so
    that exp neither overflows nor underflows wholesale
    (https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/ReduceOps.cpp).
    """
    draws, columns = values.shape[-2:]
    blocks = values.reshape(-1, draws, columns)  # (blocks, s, k)
    if weights is None:
        block_weights = np.ones((len(blocks), draws))  # (blocks, s)
    else:
        block_weights = weights.reshape(-1, draws)  # (blocks, s)
    sums = np.empty((len(blocks), columns))  # (blocks, k)
    for block in range(len(blocks)):
        for chunk in split_chunks(columns, draws):
            sums[block, chunk] = _sum_chunk(blocks[block, :, chunk], block_weights[block])
    return sums.reshape(*values.shape[:-2], columns)  # (..., k)


def _sum_chunk(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) of each column of a chunk, (s, chunk), from the weights of its
    s draws.
    """
    positive = weights[:, None] > 0  # (s, 1)
    maxima = np.max(values, axis=0, where=positive, initial=-np.inf)  # (chunk,)
    # a column without a finite value shifts by 0, so that a column of -inf gives log 0 = -inf
    maxima = np.where(np.isinf(maxima), 0.0, maxima)  # (chunk,)
    # a draw of weight 0 drops out even where exp would overflow, which gives inf · 0 = NaN
    shifted = np.where(positive, values - maxima, -np.inf)  # (s, chunk)
    exponentials = np.exp(shifted, out=shifted)  # (s, chunk)
    # a sum over the draws adds them in one order whatever the chunk's width
    sums = np.sum(weights[:, None] * exponentials, axis=0)  # (chunk,)
    with np.errstate(divide='ignore'):
        return np.log(sums) + maxima  # (chunk,)
