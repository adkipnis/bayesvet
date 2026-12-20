"""correctness.py defines the plots of the calibration's outputs: the empirical cumulative
distribution function (ECDF) of the simulation-based calibration (SBC) ranks, and the coverage.

contents:
---------
sbc        draws the ECDF of each parameter's ranks inside its simultaneous bands
coverage   draws each parameter's coverage against the levels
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
) -> None:
    """Draws the ECDF of each parameter's SBC ranks inside its simultaneous bands, as its
    difference from the uniform's ECDF unless `difference=False`.
    """
    if difference:
        shift = bands.grid  # (g,)
        ylabel = 'Δ Uniform ECDF'
    else:
        shift = np.zeros_like(bands.grid)  # (g,)
        ylabel = 'Uniform ECDF'
    look.draw_lines(ax, bands.grid, bands.ecdf - shift[:, None], names)
    present = np.flatnonzero(~np.all(np.isnan(bands.ecdf), axis=0))
    # parameters of equal counts share one band, so each distinct band is drawn once
    edges = np.concatenate([bands.lower, bands.upper])[:, present]  # (2g, p)
    _, firsts = np.unique(edges, axis=1, return_index=True)
    for parameter in present[np.sort(firsts)]:
        lower = bands.lower[:, parameter] - shift  # (g,)
        upper = bands.upper[:, parameter] - shift  # (g,)
        ax.fill_between(bands.grid, lower, upper, color='grey', alpha=0.15, linewidth=0)
    look.draw_diagonal(ax, (0, 1), (0, 0) if difference else (0, 1))
    ax.set_xlim(-0.02, 1.02)
    look.style(ax, 'SBC Fractional Rank', ylabel)
    look.annotate(ax, annotations)


# =====================================================================================
# coverage
# =====================================================================================


def coverage(
    ax: Axes,
    coverage: np.ndarray,  # (l, p)
    levels: np.ndarray,  # (l,)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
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
    look.annotate(ax, annotations)
