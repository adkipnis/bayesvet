"""plotting/correctness.py defines the plots for the correctness panel: the ranks of
simulation-based calibration (SBC), their coverage, and the estimates against the ground truth.
Each plot scores the draws first, and its `_from_scores` variant visualizes the scores it is given.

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
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet import correctness, summaries
from bayesvet.plotting import look
from bayesvet.utils import find_absent_in_targets, measure_batch_moments

# =====================================================================================
# simulation-based calibration
# =====================================================================================

# the default colors of the bands, one per distinct band label (unlabeled bands take the first)
_BAND_COLORS = ['gray', 'steelblue']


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
    """Returns each distinct band once (parameters occurring in equally many datasets share
    theirs), unlabeled and in the given color.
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
    """Returns the widest band of each band label (that of the parameter occurring in the fewest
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
    show_scores: bool = True,
) -> None:
    """Plots the ECDF of each parameter's SBC ranks inside its simultaneous bands at the given
    `level`, with the probabilistic calibration error (PCE) averaged over the present parameters.
    The band labels and band colors work as in `posterior_pit_from_scores`.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, draws.shape[1], rng, level)
    annotations = {'PCE': float(np.nanmean(correctness.probabilistic_calibration_error(ranks)))}
    if not show_scores:
        annotations = None
    posterior_pit_from_scores(ax, bands, names, colors, band_labels, band_colors, annotations)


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
    look.set_round_ticks(ax.yaxis)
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
