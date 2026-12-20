"""utils.py defines the helpers the panels share.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
The mean and standard deviation (SD) take the draws on axis -2 and their weights on axis -1.
A NaN marks a parameter or outcome absent from a dataset.

contents:
---------
split_chunks             splits datasets, parameters or outcomes into chunks of a fixed size
normalize_weights        divides each posterior's weights by their sum
log_normalize_weights    takes the log of each posterior's normalized weights
measure_mean             averages each posterior's draws
measure_moments          measures the mean and SD of each posterior's draws
correlate                returns Pearson's r over the datasets where neither value is NaN
find_absent_in_targets   finds the absent parameters or outcomes and raises on an infinite one
find_absent_in_draws     finds the absent parameters, where every draw is NaN
refuse_invalid           raises on a non-finite draw of a present value or an infinite ground truth
refuse_different_shapes  raises on a candidate and a reference of different datasets or parameters
mask_absent              sets a score to NaN wherever its parameter or outcome is absent
sum_present              sums each dataset's scores over its present outcomes
average_present          averages each dataset's scores over its present outcomes
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import pearsonr

# =====================================================================================
# chunks
# =====================================================================================
# the scores run on chunks of datasets, parameters or outcomes, so that their memory does not
# grow with the input

# number of values each array of a chunk can hold (8 MB in float64)
CHUNK_VALUES = 2**20


def split_chunks(count: int, size: int) -> list[slice]:
    """Returns the slices that split `count` datasets, parameters or outcomes of `size` values
    each into chunks of at most `CHUNK_VALUES` values.
    """
    chunk = max(1, CHUNK_VALUES // max(1, size))
    slices = []
    for start in range(0, count, chunk):
        end = start + chunk
        slices += [slice(start, end)]
    return slices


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
    Raises if a draw of a parameter that is not `absent` is NaN or infinite.
    """
    if weights is None and draws.shape[-2] == 1:
        raise ValueError('each posterior holds one draw, which leaves no SD')
    return _measure_chunks(draws, weights, absent, spread=True)  # (..., p), (..., p)


def correlate(
    estimates: np.ndarray,  # (b, p)
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Pearson's r of the estimates and the targets (over the datasets where neither is NaN).
    NaN for a parameter in fewer than 2 such datasets.
    """
    present = ~np.isnan(estimates) & ~np.isnan(targets)  # (b, p)
    correlations = np.full(estimates.shape[1], np.nan)  # (p,)
    for parameter in range(estimates.shape[1]):
        rows = present[:, parameter]
        # r needs 2 datasets, and scipy raises below that
        if np.count_nonzero(rows) < 2:
            continue
        result = pearsonr(estimates[rows, parameter], targets[rows, parameter])
        correlations[parameter] = result.statistic
    return correlations  # (p,)


# =====================================================================================
# absent parameters and outcomes, refused inputs
# =====================================================================================


def find_absent_in_targets(
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns a boolean mask, True where a parameter or outcome is absent,
    i.e. NaN in `targets`. Raises if a target is infinite.
    """
    if np.any(np.isinf(targets)):
        raise ValueError('a ground truth or outcome is infinite')
    return np.isnan(targets)  # (b, p)


def find_absent_in_draws(
    draws: np.ndarray,  # (b, s, p)
) -> np.ndarray:
    """Returns a boolean mask, True where a parameter is absent from a dataset, i.e. where
    all its draws are NaN. Only the parameters whose first draw is NaN are read in full.
    """
    absent = np.isnan(draws[:, 0])  # (b, p)
    datasets, parameters = np.nonzero(absent)  # (shortlisted,), (shortlisted,)
    for chunk in split_chunks(len(datasets), draws.shape[1]):
        chunk_datasets = datasets[chunk]
        chunk_parameters = parameters[chunk]
        # advanced indices around a slice put the shortlisted parameters first
        shortlisted = draws[chunk_datasets, :, chunk_parameters]  # (chunk, s)
        absent[chunk_datasets, chunk_parameters] = np.isnan(shortlisted).all(axis=-1)
    return absent  # (b, p)


def refuse_invalid(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
) -> None:
    """Raises if a parameter is present in `ground_truth` but NaN or infinite in `draws`.
    Raises if a parameter in `ground_truth` is infinite. The draws of an absent parameter
    are skipped.
    """
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    # a NaN or infinite draw makes its sum NaN or infinite
    _refuse_non_finite(draws.sum(axis=1), absent)


def refuse_different_shapes(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
) -> None:
    """Raises if the candidate and the reference hold different numbers of datasets or
    parameters, which numpy would broadcast against each other.
    """
    if candidate.shape[0] != reference.shape[0]:
        raise ValueError('the candidate and the reference hold different numbers of datasets')
    if candidate.shape[-1] != reference.shape[-1]:
        raise ValueError('the candidate and the reference hold different numbers of parameters')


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
    # one posterior without a leading axis is one chunk
    if draws.ndim > 2:
        chunks = split_chunks(len(draws), math.prod(draws.shape[1:]))
    else:
        chunks = [slice(None)]
    for chunk in chunks:
        block = draws[chunk]  # (chunk, ..., s, p)
        block_weights = weights[chunk]  # (chunk, ..., s)
        sums = np.einsum('...s,...sp->...p', block_weights, block)  # (chunk, ..., p)
        means[chunk] = sums / total
        # a NaN or infinite draw makes its mean NaN or infinite, also at a weight of 0
        _refuse_non_finite(means[chunk], absent[chunk])
        if not spread:
            continue
        # only an absent parameter's infinite draw can have an infinite mean here
        with np.errstate(invalid='ignore'):
            deviations = block - means[chunk][..., None, :]  # (chunk, ..., s, p)
        squares = np.square(deviations, out=deviations)  # (chunk, ..., s, p)
        sums_of_squares = np.einsum('...s,...sp->...p', block_weights, squares)  # (chunk, ..., p)
        # Σw - Σw²/Σw is s - 1 without weights, else 1 - Σw²
        corrections = total - np.sum(block_weights**2, axis=-1) / total  # (chunk, ...)
        sds[chunk] = np.sqrt(sums_of_squares / corrections[..., None])
    return means, sds  # (..., p), (..., p) or None


def _refuse_non_finite(
    values: np.ndarray,  # (..., p)
    absent: np.ndarray,  # (..., p)
) -> None:
    """Raises if a present parameter's sum or mean over its draws is not finite."""
    if not np.all(np.isfinite(values) | absent):
        raise ValueError('a draw of a present parameter or outcome is not finite')
