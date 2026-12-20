"""agreement.py defines the plots of agreement's outputs: each parameter's bias and sigma ratio,
the empirical cumulative distribution function (ECDF) of its distances, and its marginals in one
dataset.

contents:
---------
location_scale   draws each parameter's sigma ratio against its bias
distance         draws the ECDF of each parameter's distances over the datasets, beside their null
marginal         draws the ECDFs of one parameter's draws in one dataset, shading the area between
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet import summaries
from bayesvet.plotting import look
from bayesvet.utils import normalize_weights

# =====================================================================================
# bias and sigma ratio
# =====================================================================================


def location_scale(
    ax: Axes,
    bias: np.ndarray,  # (b, p)
    sigma_ratio: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws each parameter's sigma ratio against its bias."""
    look.draw_scatter(ax, bias, sigma_ratio, names)
    # a candidate in agreement sits where both lines cross
    ax.axvline(0, **look.GUIDE)
    ax.axhline(1, **look.GUIDE)
    # a sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it
    ax.set_yscale('log')
    look.set_decimal_ticks(ax.yaxis)
    look.style(ax, 'Bias', 'Sigma Ratio')
    look.annotate(ax, annotations, corner)


# =====================================================================================
# distances
# =====================================================================================


def distance(
    ax: Axes,
    distances: np.ndarray,  # (b, p)
    null: np.ndarray | None = None,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    metric: str = 'Distance',
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDF over the datasets of each parameter's distance (e.g. the Wasserstein-1
    distance or the probability integral transform distance), and in grey the ECDF of the null if
    given.
    """
    look.draw_steps(ax, distances, names)
    if null is not None:
        # a distance reads on one scale for every parameter, so one line pools their nulls,
        # drawn dashed above the lines of a candidate in agreement, which would hide it
        pooled = null[~np.isnan(null)]
        ax.ecdf(pooled, color='grey', linestyle='--', linewidth=2, alpha=0.7, label='Null')
    # a candidate in agreement and one far off differ by orders of magnitude
    ax.set_xscale('log')
    look.set_decimal_ticks(ax.xaxis)
    look.style(ax, metric, 'ECDF over Datasets')
    look.annotate(ax, annotations, corner)


# =====================================================================================
# marginals
# =====================================================================================


def marginal(
    ax: Axes,
    candidate: np.ndarray,  # (s,)
    reference: np.ndarray,  # (s',)
    weights: np.ndarray | None = None,  # (s,)
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDFs of one parameter's draws in one dataset, the candidate's weighted if given,
    and shades the area between them, which is the candidate's Wasserstein-1 distance (W1).
    """
    # the draws read in reference SDs from the reference's mean, as bias and W1 read them
    means, sds = summaries.measure_moments(reference[:, None])  # (1,), (1,)
    candidate_scaled = (candidate - means) / sds  # (s,)
    reference_scaled = (reference - means) / sds  # (s',)
    # both ECDFs stay flat between the pooled draws, so the area between them is a sum of
    # rectangles on this grid
    grid = np.sort(np.concatenate([candidate_scaled, reference_scaled]))  # (s + s',)
    candidate_steps = normalize_weights(weights, candidate.shape)  # (s,)
    reference_steps = normalize_weights(None, reference.shape)  # (s',)
    candidate_ecdf = _read_ecdf(candidate_scaled, candidate_steps, grid)  # (s + s',)
    reference_ecdf = _read_ecdf(reference_scaled, reference_steps, grid)  # (s + s',)
    ax.fill_between(
        grid, candidate_ecdf, reference_ecdf, step='post', color='crimson', alpha=0.25, linewidth=0
    )
    # metabeta's colors of the marginals, the reference drawn dashed above the line of a candidate
    # in agreement, which would hide it
    line = {'linewidth': 2, 'alpha': 0.85}
    ax.ecdf(candidate_scaled, weights=candidate_steps, color='darkgreen', label='Candidate', **line)
    ax.ecdf(reference_scaled, color='darkgoldenrod', linestyle='--', label='Reference', **line)
    look.style(ax, 'Draw', 'ECDF over Draws')
    look.annotate(ax, annotations, corner)


def _read_ecdf(
    draws: np.ndarray,  # (s,)
    steps: np.ndarray,  # (s,)
    grid: np.ndarray,  # (g,)
) -> np.ndarray:
    """Returns the ECDF of the draws at each point of the grid, each draw stepping up by its
    step.
    """
    order = np.argsort(draws)  # (s,)
    heights = np.concatenate([[0.0], np.cumsum(steps[order])])  # (s + 1,)
    positions = np.searchsorted(draws[order], grid, side='right')  # (g,)
    return heights[positions]  # (g,)
