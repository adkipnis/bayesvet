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
posterior_density           plots one parameter's posterior density in one dataset over its prior's
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, MultipleLocator

from bayesvet import correctness, summaries
from bayesvet.plotting import look
from bayesvet.utils import compute_kde, find_absent_in_targets, measure_dataset_moments

# =====================================================================================
# simulation-based calibration
# =====================================================================================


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
    band is plotted once in grey, unlabeled.
    """
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    if band_labels is None:
        columns = _find_distinct_bands(bands, present)
        labels = [None] * len(columns)
        palette = [look.BAND_COLORS[0]] * len(columns)
    else:
        columns, labels, palette = _find_widest_bands(bands, present, band_labels, band_colors)
    shown = (bands.lower[:, columns], bands.upper[:, columns], labels, palette)
    look.plot_ecdf(ax, bands.grid, bands.ecdf, names, colors, delta, shown)
    look.annotate(ax, annotations, corner)


def _find_distinct_bands(bands: correctness.Bands, present: np.ndarray) -> list[int]:
    """Returns the first present column of each distinct band, since parameters held by equally
    many datasets share their band.
    """
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, p)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    return present[np.sort(firsts)].tolist()


def _find_widest_bands(
    bands: correctness.Bands,
    present: np.ndarray,
    band_labels: list[str],
    band_colors: list[str] | None,
) -> tuple[list[int], list[str], list[str]]:
    """Returns the column of each band label's widest band (that of its fewest datasets), the
    label and its color, for every label that holds a present parameter.
    """
    # a label takes its color by its first appearance among all parameters, so that it keeps its
    # color in every cell of a grid, also where its parameters are absent
    distinct = []
    for label in band_labels:
        if label not in distinct:
            distinct += [label]
    palette = look.BAND_COLORS if band_colors is None else band_colors
    if len(distinct) > len(palette):
        raise ValueError(
            f'{len(distinct)} band labels need as many band_colors, got {len(palette)}'
        )
    widths = np.sum(bands.upper - bands.lower, axis=0)  # (p,)
    columns = []
    labels = []
    colors = []
    for label, color in zip(distinct, palette):
        members = [j for j in present if band_labels[j] == label]
        if not members:
            continue
        columns += [members[int(np.argmax(widths[members]))]]
        labels += [label]
        colors += [color]
    return columns, labels, colors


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
    `level`.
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
    # a tick every 0.1, since a small cell's automatic ticks fall to every 0.2
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    look.style_axes(ax, 'Nominal', 'Empirical')
    look.annotate(ax, annotations, corner)


def posterior_coverage(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
) -> None:
    """Plots each parameter's coverage at the reported levels, with the expected coverage error
    (ECE) and the expected absolute coverage error (EACE) averaged over the present parameters.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    annotations = {
        'ECE': float(np.nanmean(correctness.coverage_error(ranks))),
        'EACE': float(np.nanmean(correctness.absolute_coverage_error(ranks))),
    }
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
    perfect recovery puts on the diagonal. With `standardize=True`, both read in the ground
    truth's SDs from its mean, the unit of the NRMSE, so the root mean square distance of a
    parameter's points from the diagonal is its NRMSE.
    """
    if standardize:
        means, sds = measure_dataset_moments(ground_truth)  # (p,) each
        estimates = (estimates - means) / sds  # (b, p)
        ground_truth = (ground_truth - means) / sds  # (b, p)
    look.plot_scatter(ax, ground_truth, estimates, names, colors)
    complete = ~np.isnan(ground_truth) & ~np.isnan(estimates)  # (b, p)
    values = np.concatenate([ground_truth[complete], estimates[complete]])
    ends = (float(values.min()), float(values.max()))
    # span the diagonal over the values of both axes, so that autoscaling gives both the same limits
    # (also across the cells of a shared column)
    ax.plot(ends, ends, **look.GUIDE)
    look.style_axes(ax, 'Ground Truth', 'Estimate')
    # a fixed number of ticks on both axes after the look's own, so that their equal limits take
    # equal ticks (the default fits as many as each axis's length and tick labels allow)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    look.annotate(ax, annotations, corner)


def recovery(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    standardize: bool = False,
) -> None:
    """Plots each parameter's posterior means against its ground truth, in the ground truth's SDs
    if `standardize=True`, with Pearson's r and the normalized root mean squared error (NRMSE)
    averaged over the present parameters.
    """
    annotations = {
        'r': float(np.nanmean(correctness.correlation(draws, ground_truth, weights))),
        'NRMSE': float(np.nanmean(correctness.nrmse(draws, ground_truth, weights))),
    }
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = summaries.measure_mean(draws, weights, absent)  # (b, p)
    recovery_from_scores(ax, means, ground_truth, names, colors, annotations, standardize)


# =====================================================================================
# posterior density
# =====================================================================================

# the x-range's half-width in posterior SDs around the posterior mean (metabeta's cap), so that a
# posterior under a vague prior shows wider than a spike
_CAP_SDS = 40

# the points of each density's grid, ArviZ's default for its KDE
_GRID_POINTS = 512


def posterior_density(
    ax: Axes,
    draws: np.ndarray,  # (s,)
    prior: np.ndarray | None = None,  # (s'',)
    ground_truth: float | None = None,
    weights: np.ndarray | None = None,  # (s,)
) -> None:
    """Plots one parameter's posterior density in one dataset over its prior's, with the ground
    truth's line and the contraction if a prior is given.

    The x-range spans the posterior's draws and the prior's, the latter capped at the posterior
    mean ± 40 posterior SDs, and widens to the ground truth.
    """
    means, sds = summaries.measure_moments(draws[:, None], weights)  # (1,), (1,)
    lowest = float(means[0] - _CAP_SDS * sds[0])
    highest = float(means[0] + _CAP_SDS * sds[0])
    annotations = None
    if prior is not None:
        prior_grid = np.linspace(max(prior.min(), lowest), min(prior.max(), highest), _GRID_POINTS)
        prior_densities = compute_kde(prior, prior_grid)  # (g,)
        ax.plot(prior_grid, prior_densities, color='steelblue', label='Prior', **look.LINE)
        # the weights belong to the posterior's draws, so the prior's variance is that of its draws
        _, prior_sds = summaries.measure_moments(prior[:, None])  # (1,)
        contraction = summaries.measure_contraction(draws[:, None], prior_sds**2, weights)  # (1,)
        annotations = {'contraction': float(contraction[0])}
    grid = np.linspace(draws.min(), draws.max(), _GRID_POINTS)  # (g,)
    densities = compute_kde(draws, grid, weights)  # (g,)
    ax.plot(grid, densities, color='darkgreen', label='Posterior', **look.LINE)
    if ground_truth is not None:
        ax.axvline(ground_truth, **look.GUIDE)
    look.style_axes(ax, 'Draw', 'Density')
    look.annotate(ax, annotations, 'upper left')
