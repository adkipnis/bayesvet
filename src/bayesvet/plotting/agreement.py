"""agreement.py defines the plots of agreement's outputs: each parameter's mean difference and
sigma ratio, and the empirical cumulative distribution function (ECDF) of its distances.

contents:
---------
agreement   draws each parameter's sigma ratio against its mean difference
distance    draws the ECDF of each parameter's distances over the datasets, beside their null
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet.plotting import look

# =====================================================================================
# mean difference and sigma ratio
# =====================================================================================


def agreement(
    ax: Axes,
    mean_difference: np.ndarray,  # (b, p)
    sigma_ratio: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
) -> None:
    """Draws each parameter's sigma ratio against its mean difference."""
    look.draw_scatter(ax, mean_difference, sigma_ratio, names)
    # a candidate in agreement sits where both lines cross
    ax.axvline(0, **look.GUIDE)
    ax.axhline(1, **look.GUIDE)
    # a sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it
    ax.set_yscale('log')
    look.set_decimal_ticks(ax.yaxis)
    look.style(ax, 'Mean Difference (reference SDs)', 'Sigma Ratio')
    look.annotate(ax, annotations)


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
    look.annotate(ax, annotations)
