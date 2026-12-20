"""look.py defines how every plot draws, set on its own Axes and never through matplotlib's
global rcParams, so a caller's other figures keep their look.

contents:
---------
PALETTE         the colors of the parameters, by index
draw_lines      draws one line per column, leaving out a column that is NaN everywhere
draw_scatter    draws one point set per column pair, leaving out a pair with a NaN
draw_diagonal   draws the line a calibrated method follows
style           sets the grid, the spines and the axis labels
draw_ecdf       draws one ECDF per column against the grid, optionally inside bands
annotate        writes the caller's scores in a box at the top left
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import BoxStyle
from matplotlib.path import Path

# tab20's colors in their order, extended by 12 at its pastel lightness, so that a parameter
# keeps one color in every cell of a grid
PALETTE = [
    '#1f77b4',
    '#ff7f0e',
    '#2ca02c',
    '#d62728',
    '#9467bd',
    '#8c564b',
    '#e377c2',
    '#7f7f7f',
    '#bcbd22',
    '#17becf',
    '#aec7e8',
    '#ffbb78',
    '#98df8a',
    '#ff9896',
    '#c5b0d5',
    '#c49c94',
    '#f7b6d2',
    '#c7c7c7',
    '#dbdb8d',
    '#9edae5',
    '#6fd4b2',
    '#d8be8f',
    '#6ad96a',
    '#a7cc8f',
    '#ecaced',
    '#93cdb9',
    '#afcd6a',
    '#dfb7c0',
    '#6dd696',
    '#e1baa2',
    '#71d1ce',
    '#90d0a3',
]


def draw_lines(
    ax: Axes,
    x: np.ndarray,  # (k,)
    columns: np.ndarray,  # (k, p)
    names: list[str] | None,
) -> None:
    """Draws column j against x in the j-th color, labeled by its name or else by j.
    A column that is NaN everywhere belongs to an absent parameter and is left out.
    """
    for column in range(columns.shape[1]):
        values = columns[:, column]  # (k,)
        if np.all(np.isnan(values)):
            continue
        label, color = _resolve_column(column, names)
        ax.plot(x, values, label=label, color=color, linewidth=3, alpha=0.85)


def draw_scatter(
    ax: Axes,
    x: np.ndarray,  # (b, p)
    y: np.ndarray,  # (b, p)
    names: list[str] | None,
) -> None:
    """Draws column j of y against column j of x in the j-th color, labeled by its name or else
    by j, with the diagonal across the values of both axes.
    A pair with a NaN is left out, and so is a column without a complete pair.
    """
    complete = ~np.isnan(x) & ~np.isnan(y)  # (b, p)
    for column in range(x.shape[1]):
        rows = complete[:, column]  # (b,)
        if not rows.any():
            continue
        label, color = _resolve_column(column, names)
        # one path per point would bloat a PDF of many datasets, so the points are rasterized
        # while the axes and the text stay vector
        ax.scatter(
            x[rows, column],
            y[rows, column],
            s=50,
            color=color,
            alpha=0.4,
            linewidths=0,
            label=label,
            rasterized=True,
        )
    values = np.concatenate([x[complete], y[complete]])
    ends = (float(values.min()), float(values.max()))
    # the diagonal spans the values of both axes, so autoscaling gives both the same limits, also
    # on a log scale and across the cells of a shared column
    draw_diagonal(ax, ends, ends)


def draw_diagonal(ax: Axes, x: tuple[float, float], y: tuple[float, float]) -> None:
    """Draws the line a calibrated method follows, below the lines of the parameters."""
    ax.plot(x, y, linestyle='--', color='grey', linewidth=2, alpha=0.5, zorder=1)


def style(ax: Axes, xlabel: str, ylabel: str) -> None:
    """Sets a grid behind the data, hides the top and right spines and labels the axes."""
    ax.grid(True, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def draw_ecdf(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    ecdf: np.ndarray,  # (g, p)
    names: list[str] | None,
    difference: bool,
    xlabel: str,
    bands: tuple[np.ndarray, np.ndarray] | None = None,  # (g, k) each
) -> None:
    """Draws each column's empirical cumulative distribution function (ECDF) against the grid,
    inside the lower and upper edges of the bands if given, as its difference from the uniform's
    ECDF unless `difference=False`.
    """
    if difference:
        shift = grid  # (g,)
        diagonal = (0, 0)
        ylabel = 'Δ Uniform ECDF'
    else:
        shift = np.zeros_like(grid)  # (g,)
        diagonal = (0, 1)
        ylabel = 'Uniform ECDF'
    draw_lines(ax, grid, ecdf - shift[:, None], names)
    if bands is not None:
        lower, upper = bands
        for band in range(lower.shape[1]):
            edges = (lower[:, band] - shift, upper[:, band] - shift)
            ax.fill_between(grid, *edges, color='grey', alpha=0.15, linewidth=0)
    draw_diagonal(ax, (0, 1), diagonal)
    ax.set_xlim(-0.02, 1.02)
    style(ax, xlabel, ylabel)


def annotate(ax: Axes, annotations: dict[str, float] | None) -> None:
    """Writes one `name = value` line per score in a box at the top left."""
    if annotations is None:
        return
    lines = [f'{name} = {value:.3f}' for name, value in annotations.items()]
    box = {'boxstyle': _build_box, 'facecolor': (1, 1, 1, 0.7), 'edgecolor': (0, 0, 0, 0.15)}
    ax.text(
        0.05,
        0.95,
        '\n'.join(lines),
        transform=ax.transAxes,
        horizontalalignment='left',
        verticalalignment='top',
        multialignment='center',
        bbox=box,
    )


def _build_box(x0: float, y0: float, width: float, height: float, mutation_size: float) -> Path:
    """Returns the round box around the scores, without the room below their last line that the
    font keeps for descenders, so the digits sit in its vertical center.
    """
    # DejaVu Sans keeps about a quarter of its size below the baseline
    descent = 0.25 * mutation_size
    return BoxStyle.Round(pad=0.3)(x0, y0 + descent, width, height - descent, mutation_size)


# =====================================================================================
# shared steps
# =====================================================================================


def _resolve_column(column: int, names: list[str] | None) -> tuple[str, str]:
    """Returns column j's label, its name or else j, and its color, the j-th of the palette."""
    label = str(column) if names is None else names[column]
    return label, PALETTE[column % len(PALETTE)]
