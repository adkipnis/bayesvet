"""correctness.py defines the plots of correctness' outputs: the empirical cumulative
distribution function (ECDF) of the simulation-based calibration (SBC) ranks, the coverage and
the estimates against the ground truth.

contents:
---------
sbc        draws the ECDF of each parameter's ranks inside its simultaneous bands
coverage   draws each parameter's coverage against the levels
recovery   draws each parameter's estimates against its ground truth
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from bayesvet.correctness.calibration import Bands
from bayesvet.plotting import look

# =====================================================================================
# simulation-based calibration
# =====================================================================================


def sbc(
    ax: Axes,
    bands: Bands,
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    difference: bool = True,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDF of each parameter's SBC ranks inside its simultaneous bands, as its
    difference from the uniform's ECDF unless `difference=False`.
    """
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    # parameters of equal counts share one band, so each distinct band is drawn once
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, p)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    distinct = present[np.sort(firsts)]
    distinct_bands = (bands.lower[:, distinct], bands.upper[:, distinct])  # (g, k) each
    look.draw_ecdf(ax, bands.grid, bands.ecdf, names, difference, 'Fractional Rank', distinct_bands)
    look.annotate(ax, annotations, corner)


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
    look.draw_diagonal(ax, ends, ends)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    look.style(ax, 'Nominal Coverage', 'Empirical Coverage')
    look.annotate(ax, annotations, corner)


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
    look.draw_diagonal(ax, ends, ends)
    look.style(ax, 'Ground Truth', 'Estimate')
    look.annotate(ax, annotations, corner)
