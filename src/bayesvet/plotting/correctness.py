"""plotting/correctness.py defines the plots for the correctness panel: the ranks of
simulation-based calibration (SBC), their coverage, the estimates against the ground truth, and
one posterior against its prior. Each plot scores the draws first, and its `_from_scores` variant
visualizes the scores it is given. Exception: The posterior density has none, since it visualizes
the draws themselves.

Each rank is the posterior probability integral transform (PIT) of the ground truth, and the plot
of the ranks visualizes their empirical cumulative distribution function (ECDF).

contents:
---------
posterior_pit_from_scores   plots the ECDF of each parameter's ranks inside its simultaneous bands
posterior_pit               scores and plots the ECDF of each parameter's ranks inside its bands
coverage_from_scores        plots each parameter's coverage against the levels
posterior_coverage          scores and plots each parameter's coverage at the reported levels
recovery_from_scores        plots each parameter's estimates against its ground truth
recovery                    scores and plots each parameter's means against its ground truth
posterior_density           plots each parameter's posterior density in one dataset over its prior's
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from bayesvet import correctness, summaries
from bayesvet.plotting import look
from bayesvet.utils import (
    compute_kde,
    find_absent_in_draws,
    find_absent_in_targets,
    measure_batch_moments,
)

# =====================================================================================
# simulation-based calibration
# =====================================================================================

# the default colors of the bands, one per distinct band label (unlabeled bands take the first)
_BAND_COLORS = ['grey', 'steelblue']


def posterior_pit_from_scores(
    ax: Axes,
    bands: correctness.Bands,
    names: list[str] | None = None,
    colors: list[str] | None = None,
    band_labels: list[str] | None = None,
    band_colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots the ECDF of each parameter's SBC ranks inside its simultaneous bands. Shows the
    difference from the CDF of the uniform distribution unless `delta=False`.

    The parameters of one band label (e.g. the fixed effects) share their widest band, plotted
    once in the label's band color and named in the legend. Without band labels, each distinct
    band is plotted once in the first band color, unlabeled.

    Raises if there are more distinct band labels than band colors.
    """
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    palette = _BAND_COLORS if band_colors is None else band_colors
    if band_labels is None:
        shown = _find_distinct_bands(bands, present, palette[0])
    else:
        shown = _find_widest_bands(bands, present, band_labels, palette)
    look.plot_ecdf(ax, bands.grid, bands.ecdf, names, colors, delta, shown)
    look.annotate(ax, annotations, corner)


def _find_distinct_bands(
    bands: correctness.Bands, present: np.ndarray, color: str
) -> list[look.Band]:
    """Returns each distinct band once (parameters held by equally many datasets share theirs),
    unlabeled and in the given color.
    """
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, present)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    shown = []
    for j in present[np.sort(firsts)]:
        shown += [(bands.lower[:, j], bands.upper[:, j], None, color)]
    return shown


def _find_widest_bands(
    bands: correctness.Bands,
    present: np.ndarray,
    band_labels: list[str],
    palette: list[str],
) -> list[look.Band]:
    """Returns the widest band of each band label (that of its parameter held by the fewest
    datasets) with its label and color. A label without a present parameter is left out.
    """
    # assign the colors in the order in which the labels first appear among all parameters (also the
    # absent ones), so that a label keeps its color in every cell of a grid
    distinct = []
    for label in band_labels:
        if label not in distinct:
            distinct += [label]
    if len(distinct) > len(palette):
        raise ValueError(
            f'{len(distinct)} band labels need as many band_colors, got {len(palette)}'
        )
    widths = np.sum(bands.upper - bands.lower, axis=0)  # (p,)
    shown = []
    for label, color in zip(distinct, palette):
        members = [j for j in present if band_labels[j] == label]
        if not members:
            continue
        widest = members[int(np.argmax(widths[members]))]
        shown += [(bands.lower[:, widest], bands.upper[:, widest], label, color)]
    return shown


def posterior_pit(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    band_labels: list[str] | None = None,
    band_colors: list[str] | None = None,
    level: float = 0.95,
) -> None:
    """Plots the ECDF of each parameter's SBC ranks inside its simultaneous bands at the given
    `level`. The band labels and band colors work as in `posterior_pit_from_scores`.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, draws.shape[1], rng, level)
    posterior_pit_from_scores(ax, bands, names, colors, band_labels, band_colors)


# =====================================================================================
# coverage
# =====================================================================================


def coverage_from_scores(
    ax: Axes,
    shares: np.ndarray,  # (levels, p)
    levels: np.ndarray,  # (levels,)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots each parameter's coverage against the levels of its central intervals.
    Both `posterior_coverage` and `predictive_coverage` plot through it, the latter with
    prediction's coverage transposed, one line per dataset.
    """
    look.plot_lines(ax, levels, shares, names, colors)
    ends = (float(levels.min()), float(levels.max()))
    ax.plot(ends, ends, **look.GUIDE)
    look.style_axes(ax, 'Nominal', 'Empirical')
    look.annotate(ax, annotations, corner)


def posterior_coverage(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    show_scores: bool = True,
) -> None:
    """Plots each parameter's coverage at the reported levels, with the expected coverage error
    (ECE) and the expected absolute coverage error (EACE) averaged over the present parameters.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    annotations = {
        'ECE': float(np.nanmean(correctness.coverage_error(ranks))),
        'EACE': float(np.nanmean(correctness.absolute_coverage_error(ranks))),
    }
    if not show_scores:
        annotations = None
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = correctness.coverage(ranks, levels)  # (levels, p)
    coverage_from_scores(ax, shares, levels, names, colors, annotations)


# =====================================================================================
# recovery
# =====================================================================================


def recovery_from_scores(
    ax: Axes,
    estimates: np.ndarray,  # (b, p)
    ground_truth: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    standardize: bool = False,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots each parameter's estimates (e.g. posterior means) against its ground truth, which a
    perfect recovery puts on the diagonal. With `standardize=True`, both are given in SDs of the
    ground truth from its mean, the unit of the normalized root mean squared error (NRMSE). This
    way, the root mean square vertical distance of a parameter's points from the diagonal is its
    NRMSE.
    """
    if standardize:
        means, sds = measure_batch_moments(ground_truth)  # (p,) each
        estimates = (estimates - means) / sds  # (b, p)
        ground_truth = (ground_truth - means) / sds  # (b, p)
    look.plot_scatter(ax, ground_truth, estimates, names, colors)
    complete = ~np.isnan(ground_truth) & ~np.isnan(estimates)  # (b, p)
    values = np.concatenate([ground_truth[complete], estimates[complete]])
    ends = (float(values.min()), float(values.max()))
    # span the diagonal over the values of both axes, so that autoscaling gives both the same limits
    # (also across the cells of a shared column)
    ax.plot(ends, ends, **look.GUIDE)
    # give the y-axis the ticks that `style_axes` gives the x-axis, since both have the same limits
    ax.yaxis.set_major_locator(MaxNLocator(**look.TICKS))
    look.style_axes(ax, 'Ground Truth', 'Estimate')
    look.annotate(ax, annotations, corner)


def recovery(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    standardize: bool = False,
    show_scores: bool = True,
) -> None:
    """Plots each parameter's posterior means against its ground truth (in the ground truth's SDs
    if `standardize=True`), with Pearson's r and the NRMSE averaged over the present parameters.
    """
    annotations = {
        'r': float(np.nanmean(correctness.correlation(draws, ground_truth, weights))),
        'NRMSE': float(np.nanmean(correctness.nrmse(draws, ground_truth, weights))),
    }
    if not show_scores:
        annotations = None
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = summaries.measure_mean(draws, weights, absent)  # (b, p)
    recovery_from_scores(ax, means, ground_truth, names, colors, annotations, standardize)


# =====================================================================================
# posterior density
# =====================================================================================

# how far the x-range follows the prior to either side of the posterior mean, in posterior SDs
# (the full range of a vague prior would shrink the posterior to a spike)
_CAP_SDS = 12

# the height of the peak as a share of the y-axis's data range, so that a spike ends below the box
# of scores
_PEAK_SHARE = 0.8


def posterior_density(
    axes: Sequence[Axes],
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None = None,  # (s, p)
    ground_truth: np.ndarray | None = None,  # (p,)
    weights: np.ndarray | None = None,  # (s,)
    show_scores: bool = True,
) -> None:
    """Plots each parameter's posterior density in one dataset, one parameter per Axes. If given,
    the prior's density lies behind it, and a dashed line marks the ground truth. The box of scores
    holds the contraction, which needs a prior. An absent parameter's Axes stays empty.

    The x-range spans the posterior's draws, the ground truth and the prior's draws within 12
    posterior SDs of the posterior mean. The y-range leaves room for the box above the highest
    density.
    """
    absent = find_absent_in_draws(draws[None])[0]  # (p,)
    for j in np.flatnonzero(~absent):
        _plot_density(axes[j], j, draws, prior, ground_truth, weights, show_scores)


def _plot_density(
    ax: Axes,
    j: int,
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None,  # (s, p)
    ground_truth: np.ndarray | None,  # (p,)
    weights: np.ndarray | None,  # (s,)
    show_scores: bool,
) -> None:
    """Plots parameter j's posterior density over its prior's on the Axes."""
    annotations = None
    if prior is not None:
        _plot_prior(ax, prior[:, j], draws[:, j], weights)
        # measure the prior's SD without the weights, which belong to the posterior's draws
        _, prior_sds = summaries.measure_moments(prior[:, [j]])  # (1,)
        contraction = summaries.measure_contraction(draws[:, [j]], prior_sds**2, weights)  # (1,)
        annotations = {'contr.': float(contraction[0])}
    if not show_scores:
        annotations = None
    grid = np.linspace(draws[:, j].min(), draws[:, j].max(), look.GRID_POINTS)  # (g,)
    densities = compute_kde(draws[:, j], grid, weights)  # (g,)
    ax.plot(grid, densities, color=look.POSTERIOR_COLOR, label='Posterior', **look.LINE)
    if ground_truth is not None:
        ax.axvline(ground_truth[j], **look.GUIDE)
    # add the room above the peak to the data limits, since cells with a shared y-axis take the
    # union of theirs
    peak = ax.dataLim.y1
    ax.update_datalim([(grid[0], peak / _PEAK_SHARE)])
    look.style_axes(ax, 'Draw', 'Density')
    look.annotate(ax, annotations, 'upper left')


def _plot_prior(
    ax: Axes,
    prior: np.ndarray,  # (s,)
    draws: np.ndarray,  # (s,)
    weights: np.ndarray | None,  # (s,)
) -> None:
    """Plots the prior's density over all its draws, but extends the x-range only to those within
    the cap. This way, the prior still spans the whole cell if a wider posterior in the same column
    stretches the shared x-axis.
    """
    means, sds = summaries.measure_moments(draws[:, None], weights)  # (1,), (1,)
    mean = float(means[0])
    sd = float(sds[0])
    # space the grid evenly in the asinh of the posterior's z-scores, i.e. densely around the
    # posterior and sparsely in the prior's far tails, so that the prior is smooth in any x-range
    ends = np.arcsinh((np.array([prior.min(), prior.max()]) - mean) / sd)
    grid = mean + sd * np.sinh(np.linspace(ends[0], ends[1], look.GRID_POINTS))  # (g,)
    densities = compute_kde(prior, grid)  # (g,)
    # add the line as a bare artist, since `ax.plot` would extend the data limits to all its draws
    ax.add_artist(Line2D(grid, densities, color=look.PRIOR_COLOR, label='Prior', **look.LINE))
    lowest = max(float(prior.min()), mean - _CAP_SDS * sd)
    highest = min(float(prior.max()), mean + _CAP_SDS * sd)
    within_cap = (grid >= lowest) & (grid <= highest)  # (g,)
    # a posterior beyond every prior draw leaves none of them within the cap
    if within_cap.any():
        ax.update_datalim([(lowest, 0.0), (highest, float(densities[within_cap].max()))])
