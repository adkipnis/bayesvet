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
from matplotlib.ticker import MultipleLocator, PercentFormatter

from bayesvet import correctness, summaries
from bayesvet.plotting import look
from bayesvet.utils import find_absent_in_targets

# =====================================================================================
# simulation-based calibration
# =====================================================================================


def posterior_pit_from_scores(
    ax: Axes,
    bands: correctness.Bands,
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots the ECDF of each parameter's SBC ranks inside its simultaneous bands. Shows the
    difference from the CDF of the uniform distribution unless `delta=False`.
    """
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    # plot each distinct band once, since parameters held by equally many datasets share their band
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, p)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    distinct = present[np.sort(firsts)]
    distinct_bands = (bands.lower[:, distinct], bands.upper[:, distinct])  # (g, bands) each
    look.plot_ecdf(ax, bands.grid, bands.ecdf, names, colors, delta, distinct_bands)
    look.annotate(ax, annotations, corner)


def posterior_pit(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    level: float = 0.95,
) -> None:
    """Plots the ECDF of each parameter's SBC ranks inside its simultaneous bands at the given
    `level`.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, draws.shape[1], rng, level)
    posterior_pit_from_scores(ax, bands, names, colors)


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
    # a tick every 10%, since a small cell's automatic ticks fall to every 20%
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    look.style_axes(ax, 'Nominal Coverage', 'Empirical Coverage')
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
    corner: look.Corner = 'upper left',
) -> None:
    """Plots each parameter's estimates (e.g. posterior means) against its ground truth, which a
    perfect recovery puts on the diagonal.
    """
    look.plot_scatter(ax, ground_truth, estimates, names, colors)
    complete = ~np.isnan(ground_truth) & ~np.isnan(estimates)  # (b, p)
    values = np.concatenate([ground_truth[complete], estimates[complete]])
    ends = (float(values.min()), float(values.max()))
    # span the diagonal over the values of both axes, so that autoscaling gives both the same limits
    # (also across the cells of a shared column)
    ax.plot(ends, ends, **look.GUIDE)
    look.style_axes(ax, 'Ground Truth', 'Estimate')
    look.annotate(ax, annotations, corner)


def recovery(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
    colors: list[str] | None = None,
) -> None:
    """Plots each parameter's posterior means against its ground truth, with the bias, the
    normalized root mean squared error (NRMSE) and Pearson's r averaged over the present
    parameters.
    """
    annotations = {
        'bias': float(np.nanmean(correctness.bias(draws, ground_truth, weights))),
        'NRMSE': float(np.nanmean(correctness.nrmse(draws, ground_truth, weights))),
        'r': float(np.nanmean(correctness.correlation(draws, ground_truth, weights))),
    }
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = summaries.measure_mean(draws, weights, absent)  # (b, p)
    recovery_from_scores(ax, means, ground_truth, names, colors, annotations)
