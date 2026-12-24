"""correctness.py defines the plots of correctness' outputs: the empirical cumulative
distribution function (ECDF) of the ground truth's posterior probability integral transforms
(PITs), i.e. the simulation-based calibration (SBC) ranks, the coverage, and the estimates against
the ground truth. Each plot draws the scores it is given, and its wrapper scores the draws first.

contents:
---------
posterior_pit        draws the ECDF of each parameter's ranks inside its simultaneous bands
plot_posterior_pit   scores and draws the ECDF of each parameter's ranks inside its bands
coverage             draws each parameter's coverage against the levels
plot_coverage        scores and draws each parameter's coverage at the reported levels
recovery             draws each parameter's estimates against its ground truth
plot_recovery        scores and draws each parameter's posterior means against its ground truth
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from bayesvet import correctness, summaries
from bayesvet.correctness.calibration import Bands
from bayesvet.plotting import look
from bayesvet.utils import find_absent_in_targets

# =====================================================================================
# simulation-based calibration
# =====================================================================================


def posterior_pit(
    ax: Axes,
    bands: Bands,
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    delta: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDF of each parameter's SBC ranks inside its simultaneous bands, as its
    difference from the uniform's CDF unless `delta=False`.
    """
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    # parameters of equal counts share one band, so each distinct band is drawn once
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, p)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    distinct = present[np.sort(firsts)]
    distinct_bands = (bands.lower[:, distinct], bands.upper[:, distinct])  # (g, e) each
    look.draw_ecdf(ax, bands.grid, bands.ecdf, names, delta, distinct_bands)
    look.annotate(ax, annotations, corner)


def plot_posterior_pit(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
) -> None:
    """Draws the ECDF of each parameter's SBC ranks inside its 95% simultaneous bands."""
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, draws.shape[1], rng)
    posterior_pit(ax, bands, names)


# =====================================================================================
# coverage
# =====================================================================================


def coverage(
    ax: Axes,
    coverage: np.ndarray,  # (l, p)
    levels: np.ndarray,  # (l,)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws each parameter's coverage against the levels of its credible intervals.
    Prediction's coverage (b, l) enters transposed, one line per dataset.
    """
    look.draw_lines(ax, levels, coverage, names)
    ends = (float(levels.min()), float(levels.max()))
    ax.plot(ends, ends, **look.GUIDE)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    look.style_axes(ax, 'Nominal Coverage', 'Empirical Coverage')
    look.annotate(ax, annotations, corner)


def plot_coverage(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
) -> None:
    """Draws each parameter's coverage at the reported levels, with the expected coverage error
    (ECE) and the expected absolute coverage error (EACE) averaged over the parameters.
    """
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    # an absent parameter's scores are NaN, and the averages leave it out
    annotations = {
        'ECE': float(np.nanmean(correctness.coverage_error(ranks))),
        'EACE': float(np.nanmean(correctness.absolute_coverage_error(ranks))),
    }
    levels = correctness.REPORTED_LEVELS  # (l,)
    coverage(ax, correctness.coverage(ranks, levels), levels, names, annotations)


# =====================================================================================
# recovery
# =====================================================================================


def recovery(
    ax: Axes,
    estimates: np.ndarray,  # (b, p)
    ground_truth: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws each parameter's estimates (e.g. posterior means) against its ground truth, which a
    perfect recovery puts on the diagonal.
    """
    look.draw_scatter(ax, ground_truth, estimates, names)
    complete = ~np.isnan(ground_truth) & ~np.isnan(estimates)  # (b, p)
    values = np.concatenate([ground_truth[complete], estimates[complete]])
    ends = (float(values.min()), float(values.max()))
    # the diagonal spans the values of both axes, so autoscaling gives both the same limits, also
    # across the cells of a shared column
    ax.plot(ends, ends, **look.GUIDE)
    look.style_axes(ax, 'Ground Truth', 'Estimate')
    look.annotate(ax, annotations, corner)


def plot_recovery(
    ax: Axes,
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
    names: list[str] | None = None,
) -> None:
    """Draws each parameter's posterior means against its ground truth, with the bias, the
    normalized root mean squared error (NRMSE) and Pearson's r averaged over the parameters.
    """
    # an absent parameter's scores are NaN, and the averages leave it out
    annotations = {
        'bias': float(np.nanmean(correctness.bias(draws, ground_truth, weights))),
        'NRMSE': float(np.nanmean(correctness.nrmse(draws, ground_truth, weights))),
        'r': float(np.nanmean(correctness.correlation(draws, ground_truth, weights))),
    }
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = summaries.measure_mean(draws, weights, absent)  # (b, p)
    recovery(ax, means, ground_truth, names, annotations)
