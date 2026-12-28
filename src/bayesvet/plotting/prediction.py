"""plotting/prediction.py defines the plots for the prediction panel: the empirical cumulative
distribution function (ECDF) of the outcomes' probability integral transforms (PITs), their
coverage, the predictive checks and a single dataset's outcomes over its replications. Each plot
scores the replications first, and its `_from_scores` variant visualizes the scores it is given.
Exceptions: The coverage has no such variant of its own, since it shares `coverage_from_scores`
with `posterior_coverage`, and the predictive density has none, since it visualizes the
replications themselves.

contents:
---------
predictive_pit_from_scores     plots the ECDF of each dataset's PITs
predictive_pit                 scores and plots the ECDF of the PITs of all outcomes pooled
predictive_coverage            scores and plots the coverage of all outcomes pooled
predictive_check_from_scores   plots each dataset's statistic against its predictive interval
predictive_check               scores and plots each dataset's statistic against its interval
predictive_density             for a single dataset, plots the outcomes over their replications
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, MultipleLocator

from bayesvet import correctness, prediction, summaries
from bayesvet.plotting import look
from bayesvet.plotting.correctness import coverage_from_scores
from bayesvet.utils import compute_ecdf, compute_kde, find_absent_in_targets, refuse_invalid

# =====================================================================================
# probability integral transform
# =====================================================================================

# the points on which the ECDF of the PITs is read, as `posterior_pit` reads at most 999,
# so that the line of a pooled batch keeps 999 points in a PDF
_GRID = np.arange(1, 1000) / 1000  # (g,)

# the name of the one line that pools the outcomes of every dataset
_POOLED = 'Pooled'


def predictive_pit_from_scores(
    ax: Axes,
    pit: np.ndarray,  # (b, n)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots the ECDF of each dataset's PITs. Shows the difference from the CDF of the uniform
    distribution unless `delta=False`. A caller pools a batch as `pit.reshape(1, -1)`.
    """
    # no bands, since the PITs of one dataset share one posterior and are dependent
    ecdf = compute_ecdf(pit.T, _GRID)  # (g, b)
    look.plot_ecdf(ax, _GRID, ecdf, names, colors, delta)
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
    show_scores: bool = True,
) -> None:
    """Plots the coverage of all outcomes pooled over the datasets at the reported levels, with
    the expected coverage error (ECE) and the expected absolute coverage error (EACE).
    """
    pooled = _pool_pit(replications, outcomes, rng, weights)  # (1, b · n)
    annotations = {
        'ECE': float(prediction.coverage_error(pooled)[0]),
        'EACE': float(prediction.absolute_coverage_error(pooled)[0]),
    }
    if not show_scores:
        annotations = None
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = prediction.coverage(pooled, levels)  # (1, levels)
    coverage_from_scores(ax, shares.T, levels, [_POOLED], annotations=annotations)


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
    # a NaN marks an absent statistic or interval, whose dataset is left out
    complete = np.flatnonzero(~np.isnan(observed) & ~np.isnan(lower) & ~np.isnan(upper))
    order = complete[np.argsort(observed[complete])]
    positions = np.arange(len(order))
    observed = observed[order]
    lower = lower[order]
    upper = upper[order]
    outside = _find_outside(observed, lower, upper)
    # thin bars stay apart at a few hundred datasets, and the values outside are plotted larger,
    # above those inside, so they stand out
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
    level: float = 0.95,
    show_scores: bool = True,
) -> None:
    """Plots each dataset's observed statistic against the interval of its replicated values at
    the given `level`, with the share outside it and the predictive p-value averaged over the
    datasets with a statistic.
    """
    # the scores take a statistic as the last axis
    replicated_statistics = replicated[..., None]  # (b, s, 1)
    observed_statistics = observed[:, None]  # (b, 1)
    # a dataset without its statistic is NaN, which the plot and the scores leave out
    absent = find_absent_in_targets(observed_statistics)  # (b, 1)
    lower, upper = summaries.measure_intervals(
        replicated_statistics, level, weights, absent
    )  # (b, 1) each
    outside = _find_outside(observed, lower[:, 0], upper[:, 0])  # (b,)
    p_values = prediction.predictive_p_value(
        replicated_statistics, observed_statistics, weights
    )  # (b, 1)
    annotations = {
        'outside': float(np.mean(outside[~absent[:, 0]])),
        'p-value': float(np.nanmean(p_values)),
    }
    if not show_scores:
        annotations = None
    predictive_check_from_scores(ax, observed, lower[:, 0], upper[:, 0], statistic, annotations)


# =====================================================================================
# predictive density
# =====================================================================================

# the looks of the prior's replications and the posterior's, labeled for `legend`
_PRIOR = {'color': look.PRIOR_COLOR, 'label': 'Prior predictive'}
_POSTERIOR = {'color': look.POSTERIOR_COLOR, 'label': 'Posterior predictive'}


def predictive_density(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None = None,  # (s,)
    prior_replications: np.ndarray | None = None,  # (s, n)
    level: float = 0.95,
) -> None:
    """Plots a single dataset's outcome density over the median and central interval of its
    replications' densities at the given `level`, weighted across the replications, and over the
    prior's unweighted replications if given. Whole-number outcomes plot as their share of each
    value, a black line across violins of the replications' shares. Raises if an outcome is
    infinite or a present outcome's replication is NaN or infinite.

    The x-range spans the outcomes and the posterior's replications, and the prior's envelope is
    cut to it.
    """
    refuse_invalid(replications[None], outcomes[None])
    # a NaN marks an absent outcome, which is left out with its replications
    present = ~find_absent_in_targets(outcomes)  # (n,)
    if prior_replications is not None:
        refuse_invalid(prior_replications[None], outcomes[None])
        prior_replications = prior_replications[:, present]
    outcomes = outcomes[present]
    replications = replications[:, present]
    # a KDE would smooth a discrete outcome's values into a false density
    whole = np.all(outcomes % 1 == 0) and np.all(replications % 1 == 0)
    if whole:
        _plot_shares(ax, replications, outcomes, weights, prior_replications)
    else:
        _plot_densities(ax, replications, outcomes, weights, prior_replications, level)


# -------------------------------------------------------------------------------------
# continuous outcomes
# -------------------------------------------------------------------------------------


def _plot_densities(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None,  # (s,)
    prior_replications: np.ndarray | None,  # (s, n)
    level: float,
) -> None:
    """Plots the outcomes' KDE over the envelope of the replications' KDEs."""
    grid = np.linspace(
        min(outcomes.min(), replications.min()),
        max(outcomes.max(), replications.max()),
        look.GRID_POINTS,
    )  # (g,)
    if prior_replications is not None:
        _plot_envelope(ax, grid, prior_replications, None, level, **_PRIOR)
    _plot_envelope(ax, grid, replications, weights, level, **_POSTERIOR)
    ax.plot(grid, compute_kde(outcomes, grid), color='black', label='Outcomes', **look.LINE)
    look.style_axes(ax, 'Outcome', 'Density')


def _plot_envelope(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    replications: np.ndarray,  # (s, n)
    weights: np.ndarray | None,  # (s,)
    level: float,
    color: str,
    label: str,
) -> None:
    """Plots the median of the replications' KDEs as a line, labeled for `legend`, inside their
    central interval.
    """
    densities = np.stack([compute_kde(replication, grid) for replication in replications])
    median, lower, upper = _measure_envelope(densities, weights, level)  # (g,) each
    ax.fill_between(grid, lower, upper, color=color, **look.SHADE)
    ax.plot(grid, median, color=color, label=label, **look.LINE)


def _measure_envelope(
    replicated: np.ndarray,  # (s, g), a quantity of each replication at each point
    weights: np.ndarray | None,  # (s,)
    level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the weighted median of the replicated quantity at each point and the edges of its
    central interval at the given `level`.
    """
    # the median is read off the inverted CDF, as the interval's edges are
    median = np.quantile(replicated, 0.5, axis=0, method='inverted_cdf', weights=weights)  # (g,)
    lower, upper = summaries.measure_intervals(replicated, level, weights)  # (g,) each
    return median, lower, upper


# -------------------------------------------------------------------------------------
# discrete outcomes
# -------------------------------------------------------------------------------------

# the shift of the posterior's violins left of their value and the prior's right of it, so that
# neither hides the other
_DODGE = 0.2

# a violin's width, and the half-width of the outcomes' share across both violins of a value
_VIOLIN = 0.35
_REACH = 0.4

# the violins' fill, darker than a band's, since each stands alone
_BODY = {'alpha': 0.4, 'linewidth': 1}


def _plot_shares(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None,  # (s,)
    prior_replications: np.ndarray | None,  # (s, n)
) -> None:
    """Plots the outcomes' share of each value as a black line across violins of the replications'
    shares, and the prior's beside them.
    """
    values = np.unique(np.concatenate([outcomes, replications.ravel()]))  # (k,)
    positions = values  # (k,)
    if prior_replications is not None:
        positions = values - _DODGE
        _plot_violins(ax, values, values + _DODGE, prior_replications, None, **_PRIOR)
    _plot_violins(ax, values, positions, replications, weights, **_POSTERIOR)
    shares = np.mean(outcomes[:, None] == values, axis=0)  # (k,)
    # as heavy as the outcomes' density, which a figure may show beside these
    ax.hlines(
        shares, values - _REACH, values + _REACH, color='black', label='Outcomes', **look.LINE
    )
    # ticks at the values an outcome can take
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, **look.TICKS))
    # a tick every 0.2, as in the PIT plots, since a cell's automatic ticks fall to 0, 0.5 and 1
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    look.style_axes(ax, 'Outcome', 'Share')


def _plot_violins(
    ax: Axes,
    values: np.ndarray,  # (k,)
    positions: np.ndarray,  # (k,)
    replications: np.ndarray,  # (s, n)
    weights: np.ndarray | None,  # (s,)
    color: str,
    label: str,
) -> None:
    """Plots the replications' shares of each value as a violin at its position, labeled for
    `legend`.
    """
    shares = np.mean(replications[..., None] == values, axis=1)  # (s, k)
    statistics = []
    for column in shares.T:
        statistics += [_measure_violin(column, weights)]
    parts = ax.violin(statistics, positions, widths=_VIOLIN, showextrema=False)
    for body in parts['bodies']:
        body.set(facecolor=color, edgecolor=color, label=label, **_BODY)


def _measure_violin(
    shares: np.ndarray,  # (s,)
    weights: np.ndarray | None,  # (s,)
) -> dict[str, np.ndarray | float]:
    """Returns what `Axes.violin` reads: the weighted KDE of one value's shares across their range,
    or a flat line where every replication holds the value alike.
    """
    if weights is not None:
        # leave out the replications of weight 0, which leave the KDE no spread if the others agree
        weighted = weights != 0  # (s,)
        shares = shares[weighted]
        weights = weights[weighted]
    lowest = float(shares.min())
    highest = float(shares.max())
    if lowest == highest:
        # equal shares leave a KDE no spread to smooth
        coords = np.array([lowest])
        densities = np.ones(1)
    else:
        coords = np.linspace(lowest, highest, look.GRID_POINTS)  # (g,)
        densities = compute_kde(shares, coords, weights)  # (g,)
    # `Axes.violin` reads a mean and a median, which no violin here shows
    return {
        'coords': coords,
        'vals': densities,
        'min': lowest,
        'max': highest,
        'mean': np.nan,
        'median': np.nan,
    }


# =====================================================================================
# shared steps
# =====================================================================================


def _pool_pit(
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None,  # (b, s)
) -> np.ndarray:
    """Returns the PITs of all outcomes pooled as one dataset, so that a batch of many datasets
    is plotted as one line.
    """
    return prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)


def _find_outside(
    observed: np.ndarray,  # (b,)
    lower: np.ndarray,  # (b,)
    upper: np.ndarray,  # (b,)
) -> np.ndarray:
    """Returns which observed values fall outside their interval."""
    # a value on its interval's edge counts as inside, as in prediction's coverage
    return (observed < lower) | (observed > upper)  # (b,)
