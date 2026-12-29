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
from matplotlib.ticker import FixedLocator

from bayesvet import correctness, prediction, summaries
from bayesvet.plotting import look
from bayesvet.plotting.correctness import coverage_from_scores
from bayesvet.utils import (
    compute_ecdf,
    compute_kde,
    find_absent_in_targets,
    measure_bandwidth,
    normalize_weights,
    refuse_invalid,
)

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

# the color and legend label of the observed values outside their interval, also in the rootogram
_OUTSIDE = {'color': 'crimson', 'label': 'Outside'}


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
        linewidths=0,
        zorder=4,
        **_OUTSIDE,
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

# the colors and legend labels of the prior and posterior predictive, and of the outcomes
_PRIOR = {'color': look.PRIOR_COLOR, 'label': 'Prior predictive'}
_POSTERIOR = {'color': look.POSTERIOR_COLOR, 'label': 'Posterior predictive'}
_OUTCOMES = {'color': 'black', 'label': 'Outcomes'}

# extend the line of the outcomes' proportion on each side of its value (across both violins, but
# short of the next count)
_OUTCOME_REACH = 0.4

# the largest outcome of a rootogram (the lines of more counts would run together)
_LARGEST_COUNT = 30


def predictive_density(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None = None,  # (s,)
    prior_replications: np.ndarray | None = None,  # (s, n)
    level: float = 0.95,
) -> None:
    """Plots the density of a single dataset's outcomes over the densities of its replications,
    which are shown at the (weighted) median, plus the predictive interval at the given `level`. If
    `prior_replications` are provided, their unweighted median and interval are plotted in the
    background.

    Counts up to 30 are plotted as a rootogram: the outcomes' proportion of each count as a black
    line over the central intervals of the replications' proportions at the `level` (light) and at
    50% (dark). The line is red if it falls outside the interval at the `level`, and the prior only
    shows its interval at the `level`. The proportions are on a square-root scale (after Säilynoja
    et al., 2025, fig. 19b). Larger counts are plotted as densities, all with the bandwidth of the
    outcomes (or as a rootogram if all outcomes are equal, since they have no bandwidth then).

    For binary outcomes, we plot the outcomes' proportion of each value as a black line across
    violins of the replications' proportions.

    The outcomes alone decide between these plots of counts, so that every method in a column of
    `comparison` gets the same one.

    Raises if an outcome is infinite or a present outcome's replication is NaN or infinite.
    """
    refuse_invalid(replications[None], outcomes[None])
    # a NaN marks an absent outcome, which is left out with its replications
    present = ~find_absent_in_targets(outcomes)  # (n,)
    if prior_replications is not None:
        refuse_invalid(prior_replications[None], outcomes[None])
        prior_replications = prior_replications[:, present]
    outcomes = outcomes[present]
    replications = replications[:, present]
    values = np.concatenate([outcomes, replications.ravel()])
    whole = np.all(values % 1 == 0)
    counts = whole and np.all(values >= 0)
    # equal outcomes have no spread to set the bandwidth of the densities
    equal = whole and np.all(outcomes == outcomes[:1])
    # a KDE would smooth binary outcomes and small counts into a false density
    if counts and np.all(outcomes <= 1):
        _plot_binary(ax, replications, outcomes, weights, prior_replications)
    elif equal or (counts and outcomes.max() <= _LARGEST_COUNT):
        _plot_rootogram(ax, replications, outcomes, weights, prior_replications, level)
    else:
        # a replication of (nearly) equal counts would spike at a bandwidth of its own
        bandwidth = measure_bandwidth(outcomes) if whole else None
        _plot_densities(ax, replications, outcomes, weights, prior_replications, level, bandwidth)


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
    bandwidth: float | None,
) -> None:
    """Plots the outcomes' KDE over the median and central interval of the replications' KDEs.
    Without a `bandwidth`, each KDE uses its own.
    """
    start = min(outcomes.min(), replications.min())
    stop = max(outcomes.max(), replications.max())
    grid = np.linspace(start, stop, look.GRID_POINTS)  # (g,)
    if prior_replications is not None:
        _plot_envelope(ax, grid, prior_replications, None, level, bandwidth, **_PRIOR)
    _plot_envelope(ax, grid, replications, weights, level, bandwidth, **_POSTERIOR)
    ax.plot(grid, compute_kde(outcomes, grid), **_OUTCOMES, **look.LINE)
    look.style_axes(ax, 'Outcome', 'Density')


def _plot_envelope(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    replications: np.ndarray,  # (s, n)
    weights: np.ndarray | None,  # (s,)
    level: float,
    bandwidth: float | None,
    color: str,
    label: str,
) -> None:
    """Plots the median of the replications' KDEs as a line inside their central interval."""
    densities = []
    for replication in replications:
        densities += [compute_kde(replication, grid, bandwidth=bandwidth)]
    densities = np.stack(densities)  # (s, g)
    # use the quantile method of the interval's edges
    median = np.quantile(densities, 0.5, axis=0, method='inverted_cdf', weights=weights)  # (g,)
    lower, upper = summaries.measure_intervals(densities, level, weights)  # (g,) each
    ax.fill_between(grid, lower, upper, color=color, **look.SHADE)
    ax.plot(grid, median, color=color, label=label, **look.LINE)


# -------------------------------------------------------------------------------------
# counts
# -------------------------------------------------------------------------------------

# the level of the dark region
_INNER_LEVEL = 0.5

# the two regions overlap, so give the dark one the opacity at which both add up to INNER_ALPHA
_DARK_ALPHA = 1 - (1 - look.INNER_ALPHA) / (1 - look.OUTER_ALPHA)

# the ticks of the proportions, denser near 0, where the square-root scale spreads the rare counts
_PROPORTION_TICKS = [0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1]


def _plot_rootogram(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None,  # (s,)
    prior_replications: np.ndarray | None,  # (s, n)
    level: float,
) -> None:
    """Plots the outcomes' proportion of each count as a line over the central intervals of the
    replications' proportions at the `level` and at 50%. The line is red if it falls outside the
    interval at the `level`. If `prior_replications` are provided, their interval at the `level` is
    plotted in the background.
    """
    taken = np.unique(np.concatenate([outcomes, replications.ravel()]))
    # add the neighbors of each count, so that the steps drop to 0 where no count is taken
    values = np.unique(np.concatenate([taken - 1, taken, taken + 1]))[1:-1]  # (k,)
    if prior_replications is not None:
        prior_proportions = _measure_proportions(prior_replications, values)  # (s, k)
        # leave out the prior's 50%, which would blend with the posterior into a third shade
        prior_interval = summaries.measure_intervals(prior_proportions, level)  # (k,) each
        _plot_steps(ax, values, prior_interval, look.OUTER_ALPHA, **_PRIOR)
    replicated = _measure_proportions(replications, values)  # (s, k)
    inner = summaries.measure_intervals(replicated, _INNER_LEVEL, weights)  # (k,) each
    outer = summaries.measure_intervals(replicated, level, weights)  # (k,) each
    _plot_steps(ax, values, inner, _DARK_ALPHA, **_POSTERIOR)
    _plot_steps(ax, values, outer, look.OUTER_ALPHA, **_POSTERIOR)
    proportions = _measure_proportions(outcomes, values)  # (k,)
    outside = _find_outside(proportions, *outer)  # (k,)
    # only plot a line at the counts that the outcomes or the replications take
    inside = np.isin(values, taken) & ~outside  # (k,)
    for shown, style in [(inside, _OUTCOMES), (outside, _OUTSIDE)]:
        starts = values[shown] - _OUTCOME_REACH
        ends = values[shown] + _OUTCOME_REACH
        ax.hlines(proportions[shown], starts, ends, **style, **look.LINE)
    # keep the rare counts visible, but label the axis with the proportions themselves
    ax.set_yscale('function', functions=(_take_root, _square))
    look.set_round_ticks(ax.xaxis, integer=True)
    ax.yaxis.set_major_locator(FixedLocator(_PROPORTION_TICKS))
    ax.yaxis.set_major_formatter('{x:g}')
    look.style_axes(ax, 'Outcome', 'Proportion')


def _plot_steps(
    ax: Axes,
    values: np.ndarray,  # (k,)
    interval: tuple[np.ndarray, np.ndarray],  # (k,) each
    alpha: float,
    color: str,
    label: str,
) -> None:
    """Fills the `interval` of the replications' proportions as one connected step per value."""
    lower, upper = interval
    edges = np.column_stack([values - 0.5, values + 0.5]).ravel()  # (2k,)
    # with a width of its own, the edge keeps an interval of a single proportion visible
    style = {'color': color, 'alpha': alpha, 'linewidth': 1, 'label': label}
    ax.fill_between(edges, np.repeat(lower, 2), np.repeat(upper, 2), **style)


def _take_root(proportions: np.ndarray) -> np.ndarray:
    # the margin of the axis reaches below 0
    return np.sign(proportions) * np.sqrt(np.abs(proportions))


def _square(roots: np.ndarray) -> np.ndarray:
    return np.sign(roots) * roots**2


# -------------------------------------------------------------------------------------
# binary outcomes
# -------------------------------------------------------------------------------------

# shift the posterior's violins to the left of their value and the prior's to the right, so that
# neither hides the other
_VIOLIN_SHIFT = 0.2

# keep the two violins of a value apart (each is narrower than twice the shift)
_VIOLIN_WIDTH = 0.35

# fill the violins darker than a band (they have no median line)
_VIOLIN_STYLE = {'alpha': 0.4, 'linewidth': 1}


def _plot_binary(
    ax: Axes,
    replications: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    weights: np.ndarray | None,  # (s,)
    prior_replications: np.ndarray | None,  # (s, n)
) -> None:
    """Plots the outcomes' proportion of each value as a black line across the violins of the
    replications' proportions (the posterior's and, if given, the prior's beside them).
    """
    values = np.unique(np.concatenate([outcomes, replications.ravel()]))  # (k,)
    positions = values  # (k,)
    if prior_replications is not None:
        positions = values - _VIOLIN_SHIFT
        prior_proportions = _measure_proportions(prior_replications, values)  # (s, k)
        _plot_violins(ax, values + _VIOLIN_SHIFT, prior_proportions, None, **_PRIOR)
    replicated = _measure_proportions(replications, values)  # (s, k)
    _plot_violins(ax, positions, replicated, weights, **_POSTERIOR)
    proportions = _measure_proportions(outcomes, values)  # (k,)
    starts = values - _OUTCOME_REACH  # (k,)
    ends = values + _OUTCOME_REACH  # (k,)
    ax.hlines(proportions, starts, ends, **_OUTCOMES, **look.LINE)
    look.set_round_ticks(ax.xaxis, integer=True)
    # give the y-axis the ticks that `style_axes` gives a linear x-axis (proportions from 0 to 1
    # would otherwise only tick at 0, 0.5 and 1)
    look.set_round_ticks(ax.yaxis)
    look.style_axes(ax, 'Outcome', 'Proportion')


def _plot_violins(
    ax: Axes,
    positions: np.ndarray,  # (k,)
    proportions: np.ndarray,  # (s, k)
    weights: np.ndarray | None,  # (s,)
    color: str,
    label: str,
) -> None:
    """Plots one violin per value at its position, which shows how the proportion of the value
    varies across the replications.
    """
    statistics = [_measure_violin(column, weights) for column in proportions.T]
    parts = ax.violin(statistics, positions, widths=_VIOLIN_WIDTH, showextrema=False)
    for body in parts['bodies']:
        body.set(facecolor=color, edgecolor=color, label=label, **_VIOLIN_STYLE)


def _measure_violin(
    proportions: np.ndarray,  # (s,)
    weights: np.ndarray | None,  # (s,)
) -> dict[str, np.ndarray | float]:
    """Returns the statistics from which `Axes.violin` plots the proportions of one value: their
    (weighted) KDE over their range.
    """
    normalized = normalize_weights(weights, proportions.shape)  # (s,)
    # leave out the replications of weight 0 (the KDE has no spread if all others are equal)
    weighted = normalized > 0  # (s,)
    proportions = proportions[weighted]
    normalized = normalized[weighted]
    lowest = float(proportions.min())
    highest = float(proportions.max())
    if lowest == highest:
        # a KDE needs at least two distinct proportions
        coords = np.array([lowest])
        densities = np.ones(1)
    else:
        coords = np.linspace(lowest, highest, look.GRID_POINTS)  # (g,)
        densities = compute_kde(proportions, coords, normalized)  # (g,)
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


def _measure_proportions(
    samples: np.ndarray,  # (..., n)
    values: np.ndarray,  # (k,)
) -> np.ndarray:
    """Returns the proportion of each value among the n outcomes of each sample."""
    proportions = np.empty((*samples.shape[:-1], values.size))
    for index, value in enumerate(values):
        proportions[..., index] = np.mean(samples == value, axis=-1)
    return proportions  # (..., k)


def _find_outside(
    observed: np.ndarray,  # (b,) or (k,)
    lower: np.ndarray,  # (b,) or (k,)
    upper: np.ndarray,  # (b,) or (k,)
) -> np.ndarray:
    """Returns which observed values fall outside their interval."""
    # a value on its interval's edge counts as inside, as in prediction's coverage
    return (observed < lower) | (observed > upper)  # (b,) or (k,)
