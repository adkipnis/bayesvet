"""utils.py defines the helpers the panels and the plots share.

Each posterior holds s draws and optionally one weight per draw (from importance sampling).
A NaN marks a parameter or outcome absent from a dataset.

contents:
---------
split_chunks             splits datasets, parameters or outcomes into chunks of a fixed size
normalize_weights        divides each posterior's weights by their sum
log_normalize_weights    takes the log of each posterior's normalized weights
correlate                returns Pearson's r over the datasets where neither value is NaN
measure_batch_moments    returns each column's mean and SD over the datasets that hold it
find_absent_in_targets   finds the absent parameters or outcomes and raises on an infinite one
find_absent_in_draws     finds the absent parameters, where every draw is NaN
refuse_non_finite        raises on a present parameter's non-finite sum over draws
refuse_invalid           raises on a non-finite draw of a present value or an infinite target
refuse_different_shapes  raises on a candidate and a reference of different datasets or parameters
mask_absent              sets a score to NaN wherever its parameter or outcome is absent
sum_present              sums each dataset's scores over its present outcomes
average_present          averages each dataset's scores over its present outcomes
compute_ecdf             computes the share of each column's values at or below each grid point
measure_bandwidth        returns the bandwidth of a sample's density estimate
compute_kde              estimates the weighted density of a sample at each grid point
compute_pair_kde         estimates the weighted density of a pair at each grid point
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import gaussian_kde, pearsonr

# =====================================================================================
# chunks
# =====================================================================================
# the scores run on chunks of datasets, parameters or outcomes, so that their memory does not
# grow with the input

# number of values each array of a chunk can hold (8 MB in float64)
CHUNK_VALUES = 2**20


def split_chunks(count: int, size: int) -> list[slice]:
    """Returns the slices that split `count` items of `size` values each into chunks
    of at most `CHUNK_VALUES` values (or of one item if it holds more on its own).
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


# =====================================================================================
# moments and correlation across datasets
# =====================================================================================


def correlate(
    estimates: np.ndarray,  # (b, p)
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns the Pearson correlation over datasets between `estimates` and `targets`.
    Requires presence in at least 2 datasets, otherwise NaN for that parameter.
    """
    present = ~np.isnan(estimates) & ~np.isnan(targets)  # (b, p)
    correlations = np.full(estimates.shape[1], np.nan)  # (p,)
    for parameter in range(estimates.shape[1]):
        rows = present[:, parameter]
        # r needs at least 2 datasets (scipy raises otherwise)
        if np.count_nonzero(rows) < 2:
            continue
        result = pearsonr(estimates[rows, parameter], targets[rows, parameter])
        correlations[parameter] = result.statistic
    return correlations  # (p,)


def measure_batch_moments(
    values: np.ndarray,  # (b, p)
) -> tuple[np.ndarray, np.ndarray]:
    """Returns each column's mean and SD (with ddof=1) over the datasets that hold it,
    both NaN for a column that fewer than 2 datasets hold.
    """
    datasets_per_parameter = np.count_nonzero(~np.isnan(values), axis=0)  # (p,)
    # the SD with ddof=1 needs at least 2 datasets (numpy warns otherwise)
    valid = datasets_per_parameter >= 2  # (p,)
    means = np.full(values.shape[1], np.nan)  # (p,)
    sds = np.full(values.shape[1], np.nan)  # (p,)
    # compress copies in C order, such that sums keep their last bit
    held = values.compress(valid, axis=1)  # (b, valid)
    means[valid] = np.nanmean(held, axis=0)
    sds[valid] = np.nanstd(held, axis=0, ddof=1)
    return means, sds  # (p,), (p,)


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


def refuse_non_finite(
    values: np.ndarray,  # (..., p)
    absent: np.ndarray,  # (..., p)
) -> None:
    """Raises if a present parameter's sum over its draws would be non-finite."""
    if not np.all(np.isfinite(values) | absent):
        raise ValueError('a draw of a present parameter or outcome is not finite')


def refuse_invalid(
    draws: np.ndarray,  # (b, s, p)
    targets: np.ndarray,  # (b, p)
) -> None:
    """Raises if a parameter or outcome is present in `targets` but NaN or infinite in `draws`.
    Raises if a target is infinite. The draws of an absent parameter or outcome are skipped.
    """
    absent = find_absent_in_targets(targets)  # (b, p)
    # a NaN or infinite draw makes its sum NaN or infinite
    refuse_non_finite(draws.sum(axis=1), absent)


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
    targets: np.ndarray,  # (b, p)
) -> np.ndarray:
    """Returns scores with NaN for absent parameters or outcomes."""
    return np.where(np.isnan(targets), np.nan, scores)  # (b, p)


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
# empirical cumulative distribution function
# =====================================================================================


def compute_ecdf(
    values: np.ndarray,  # (b, p)
    grid: np.ndarray,  # (g,)
) -> np.ndarray:
    """Returns the share of each column's present `values` at or below each point of the `grid`.
    Based on the eponymous function in ArviZ:
    https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/ecdf_utils.py
    """
    p = values.shape[1]
    g = len(grid)
    positions = np.empty((g, p))
    counts = np.count_nonzero(~np.isnan(values), axis=0)  # (p,)
    # sort each column separately. np.sort puts NaN at the tail (above all numeric values)
    ordered = np.sort(values, axis=0)  # (b, p)
    for column in range(p):
        # get each `grid` point's position if it were inserted in `ordered`
        positions[:, column] = np.searchsorted(ordered[:, column], grid, side='right')
    # a column without a present value gets 0 / 0, i.e. no ECDF
    with np.errstate(invalid='ignore'):
        return positions / counts  # (g, p)


# =====================================================================================
# kernel density estimate
# =====================================================================================

# skip the mirror images of a pair's grid that lie further out than _MIRROR_REACH bandwidths (they
# add nothing visible)
_MIRROR_REACH = 4


def measure_bandwidth(
    values: np.ndarray,  # (s,)
    weights: np.ndarray | None = None,  # (s,)
) -> float:
    """Returns the SD of the kernels in the (weighted) kernel density estimate (KDE) of the values,
    by Scott's rule.
    """
    return float(np.sqrt(gaussian_kde(values, weights=weights).covariance[0, 0]))


def compute_kde(
    values: np.ndarray,  # (s,)
    grid: np.ndarray,  # (g,)
    weights: np.ndarray | None = None,  # (s,)
    bandwidth: float | None = None,
) -> np.ndarray:
    """Returns the weighted KDE of the values at each grid point.
    It reflects the kernels at each end of the range across `values` or `grid`,
    whichever lies further out. This way, a sample piled at a bound (e.g. a scale near 0)
    neither dips at that bound, nor does it have a tail beyond it.

    If a `bandwidth` is provided, it replaces that of the values (which is 0 if all are equal).

    Based on `kde_convolution` in
    https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/density.py
    """
    normalized = normalize_weights(weights, values.shape)  # (s,)
    # a few values (e.g. one dataset's outcomes) span less than their support,
    # but a wider grid gets closer to such ends
    lowest = min(values.min(), grid.min())
    highest = max(values.max(), grid.max())
    images = _mirror(grid, lowest, highest)  # (3g,)
    if bandwidth is None:
        densities = gaussian_kde(values, weights=normalized)(images)  # (3g,)
    else:
        # sum the kernels here, since scipy only takes a bandwidth relative to the SD of the values
        # (which is 0 if all are equal). Repeated values (e.g. counts) share a single kernel
        distinct, index = np.unique(values, return_inverse=True)  # (k,), (s,)
        shares = np.bincount(index, normalized)  # (k,)
        distances = (images[:, None] - distinct) / bandwidth  # (3g, k)
        # write out the normal density, since scipy's `norm.pdf` takes twice as long
        kernels = np.exp(-0.5 * distances**2)  # (3g, k)
        densities = kernels @ shares / (bandwidth * math.sqrt(2 * math.pi))  # (3g,)
    # fold the density back inside at the ends
    return densities.reshape(3, -1).sum(axis=0)  # (g,)


def _mirror(
    grid: np.ndarray,  # (g,)
    lowest: float,
    highest: float,
) -> np.ndarray:
    """Returns the grid, its mirror image across the lowest end and that across the highest."""
    return np.concatenate([grid, 2 * lowest - grid, 2 * highest - grid])  # (3g,)


def compute_pair_kde(
    pair: np.ndarray,  # (s, 2)
    x: np.ndarray,  # (g,)
    y: np.ndarray,  # (g,)
    weights: np.ndarray | None = None,  # (s,)
) -> np.ndarray:
    """Returns the weighted KDE of the pair at each point of the grid that `x` and `y` span.
    It reflects the kernels at the ends of both, as `compute_kde` does. Thus, `x` and `y` must reach
    the outermost draws.
    """
    kde = gaussian_kde(pair.T, weights=weights)
    x_reach, y_reach = _MIRROR_REACH * np.sqrt(np.diag(kde.covariance))
    x_index, x_images = _find_near_images(x, x_reach)  # (near_x,), (near_x,)
    y_index, y_images = _find_near_images(y, y_reach)  # (near_y,), (near_y,)
    points = np.stack(np.meshgrid(x_images, y_images))  # (2, near_y, near_x)
    image_densities = kde(points.reshape(2, -1)).reshape(y_images.size, x_images.size)
    # fold the density back inside at the ends
    densities = np.zeros((y.size, x.size))
    np.add.at(densities, np.ix_(y_index, x_index), image_densities)
    return densities  # (g, g)


def _find_near_images(
    grid: np.ndarray,  # (g,)
    reach: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the points of the grid and of its mirror images that lie within `reach` of the grid,
    each as its index in the grid and its position.
    """
    lowest = grid[0]
    highest = grid[-1]
    images = _mirror(grid, lowest, highest)  # (3g,)
    near = np.flatnonzero((images >= lowest - reach) & (images <= highest + reach))
    index = near % grid.size  # each mirror image keeps the order of the grid
    return index, images[near]  # (near,), (near,)
