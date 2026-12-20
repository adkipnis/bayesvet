"""prediction.py defines the plots of prediction's outputs: the empirical cumulative distribution
function (ECDF) of the probability integral transforms (PITs) and the predictive checks.

contents:
---------
predictive_pit     draws the ECDF of each row's PITs
predictive_check   draws each dataset's observed statistic against its predictive interval
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet.plotting import look
from bayesvet.utils import read_ecdf

# =====================================================================================
# probability integral transform
# =====================================================================================

# the points on which the ECDF of the PITs is read, as `posterior_pit` reads at most 999 grid points, so
# that the line of a pooled batch keeps 999 points in a PDF
_GRID = np.arange(1, 1000) / 1000  # (g,)


def predictive_pit(
    ax: Axes,
    pit: np.ndarray,  # (b, n)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDF of each row's PITs (e.g. a dataset's outcomes), as its difference from the
    uniform's ECDF unless `delta=False`. A caller pools a batch as `pit.reshape(1, -1)`.
    """
    # no bands, since the PITs of one dataset share one posterior and are dependent
    ecdf = read_ecdf(pit.T, _GRID)  # (g, b)
    look.draw_ecdf(ax, _GRID, ecdf, names, delta)
    look.annotate(ax, annotations, corner)


# =====================================================================================
# predictive checks
# =====================================================================================


def predictive_check(
    ax: Axes,
    observed: np.ndarray,  # (b,)
    lower: np.ndarray,  # (b,)
    upper: np.ndarray,  # (b,)
    statistic: str = 'Statistic',
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws each dataset's observed statistic against its predictive interval (e.g. from
    `summaries.measure_intervals` on the replicated statistics), sorted by the observed value.
    """
    # a NaN marks an absent statistic, whose dataset is left out, and the datasets kept are
    # sorted by their observed value
    complete = np.flatnonzero(~np.isnan(observed) & ~np.isnan(lower) & ~np.isnan(upper))
    order = complete[np.argsort(observed[complete])]
    positions = np.arange(len(order))
    observed = observed[order]
    lower = lower[order]
    upper = upper[order]
    # a value on its interval's edge counts as inside, as in prediction's coverage
    outside = (observed < lower) | (observed > upper)
    # thin bars stay apart at a few hundred datasets, and the misses are drawn larger, above the
    # values inside, so they stand out
    ax.vlines(positions, lower, upper, color='0.75', linewidth=0.8, label='Interval')
    ax.scatter(
        positions[~outside],
        observed[~outside],
        s=6,
        color='black',
        linewidths=0,
        zorder=3,
        label='Inside',
    )
    ax.scatter(
        positions[outside],
        observed[outside],
        s=16,
        color='crimson',
        linewidths=0,
        zorder=4,
        label='Outside',
    )
    look.style(ax, 'Dataset (sorted)', statistic)
    look.annotate(ax, annotations, corner)
