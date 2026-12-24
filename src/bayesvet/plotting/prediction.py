"""prediction.py defines the plots of prediction's outputs: the empirical cumulative distribution
function (ECDF) of the probability integral transforms (PITs), their coverage and the predictive
checks. Each plot scores the replications first, and its `_from_scores` form visualizes the
scores it is given.

contents:
---------
predictive_pit_from_scores     plots the ECDF of each row's PITs
predictive_pit                 scores and plots the PITs of all outcomes pooled
predictive_coverage            scores and plots the coverage of all outcomes pooled
predictive_check_from_scores   plots each dataset's statistic against its predictive interval
predictive_check               scores and plots each dataset's statistic against its interval
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet import correctness, prediction, summaries
from bayesvet.plotting import look
from bayesvet.plotting.correctness import coverage_from_scores
from bayesvet.utils import compute_ecdf, find_absent_in_targets

# =====================================================================================
# probability integral transform
# =====================================================================================

# the points on which the ECDF of the PITs is read, as `posterior_pit` reads at most 999 grid points, so
# that the line of a pooled batch keeps 999 points in a PDF
_GRID = np.arange(1, 1000) / 1000  # (g,)

# the name of the one row that pools the outcomes of every dataset
_POOLED = 'all outcomes'


def predictive_pit_from_scores(
    ax: Axes,
    pit: np.ndarray,  # (b, n)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots the ECDF of each row's PITs (e.g. a dataset's outcomes), as its difference from the
    uniform's CDF unless `delta=False`. A caller pools a batch as `pit.reshape(1, -1)`.
    """
    # no bands, since the PITs of one dataset share one posterior and are dependent
    ecdf = compute_ecdf(pit.T, _GRID)  # (g, b)
    look.plot_ecdf(ax, _GRID, ecdf, names, delta)
    look.annotate(ax, annotations, corner)


def predictive_pit(
    ax: Axes,
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
) -> None:
    """Plots the ECDF of the PITs of all outcomes pooled over the datasets."""
    predictive_pit_from_scores(ax, _pool_pit(replications, outcomes, rng, weights), [_POOLED])


def predictive_coverage(
    ax: Axes,
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
) -> None:
    """Plots the coverage of all outcomes pooled over the datasets at the reported levels, with
    the expected coverage error (ECE) and the expected absolute coverage error (EACE).
    """
    pooled = _pool_pit(replications, outcomes, rng, weights)  # (1, b · n)
    annotations = {
        'ECE': float(prediction.coverage_error(pooled)[0]),
        'EACE': float(prediction.absolute_coverage_error(pooled)[0]),
    }
    levels = correctness.REPORTED_LEVELS  # (l,)
    shares = prediction.coverage(pooled, levels)  # (1, l)
    coverage_from_scores(ax, shares.T, levels, [_POOLED], annotations)


# =====================================================================================
# predictive checks
# =====================================================================================


def predictive_check_from_scores(
    ax: Axes,
    observed: np.ndarray,  # (b,)
    lower: np.ndarray,  # (b,)
    upper: np.ndarray,  # (b,)
    statistic: str = 'Statistic',
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots each dataset's observed statistic against its predictive interval (e.g. from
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
    # thin bars stay apart at a few hundred datasets, and the misses are plotted larger, above the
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
    look.style_axes(ax, 'Dataset (sorted)', statistic)
    look.annotate(ax, annotations, corner)


def predictive_check(
    ax: Axes,
    replicated: np.ndarray,  # (b, s), a statistic of each replication
    observed: np.ndarray,  # (b,), the statistic of the outcomes
    weights: np.ndarray | None = None,  # (b, s)
    statistic: str = 'Statistic',
) -> None:
    """Plots each dataset's observed statistic against the 95% interval of its replicated values,
    with the share of datasets outside and the mean predictive p-value.
    """
    # the scores take a statistic as the last axis
    replicated_statistics = replicated[..., None]  # (b, s, 1)
    observed_statistics = observed[:, None]  # (b, 1)
    # a dataset without its statistic is NaN, which the plot and the scores leave out
    absent = find_absent_in_targets(observed_statistics)  # (b, 1)
    lower, upper = summaries.measure_intervals(replicated_statistics, 0.95, weights, absent)
    outside = (observed < lower[:, 0]) | (observed > upper[:, 0])  # (b,)
    p_values = prediction.predictive_p_value(replicated_statistics, observed_statistics, weights)
    annotations = {
        'outside': float(np.mean(outside[~absent[:, 0]])),
        'p-value': float(np.nanmean(p_values)),
    }
    predictive_check_from_scores(ax, observed, lower[:, 0], upper[:, 0], statistic, annotations)


# =====================================================================================
# shared steps
# =====================================================================================


def _pool_pit(
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None,  # (b, s)
) -> np.ndarray:
    """The PITs of all outcomes as one row, so that a batch of many datasets is plotted as one
    line.
    """
    return prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)
