"""look.py defines how every plot draws, set on its own Axes and never through matplotlib's
global rcParams, so a caller's other figures keep their look.

contents:
---------
LINE                the style of the lines of the parameters, the rows or the marginals
GUIDE               the style of the lines a calibrated method follows
Corner              the corners where the box of scores may sit
draw_lines          draws one line per column, leaving out a column that is NaN everywhere
draw_steps          draws the ECDF of each column's present values, as steps
draw_scatter        draws one point set per column pair, leaving out a pair with a NaN
style               sets the grid, the spines, the margins and the axis labels
set_decimal_ticks   writes the ticks of a log scale as decimals
draw_ecdf           draws one ECDF per column against the grid, optionally inside bands
annotate            writes the caller's scores in a box at the corner given
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.patches import BoxStyle
from matplotlib.path import Path
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

# =====================================================================================
# colors, line styles and corners
# =====================================================================================

# tab10's colors, then tab20's light shades, then 12 more at their pastel lightness, so that
# a parameter keeps one color in every cell of a grid
_PALETTE = [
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

# the lines of the parameters, the rows or the marginals
LINE = {'linewidth': 3, 'alpha': 0.85}

# the dashed grey lines a calibrated method follows, or where a candidate in agreement sits,
# drawn below the parameters
GUIDE = {'linestyle': '--', 'color': 'grey', 'linewidth': 2, 'alpha': 0.5, 'zorder': 1}

# the corners of an Axes, as matplotlib names them
Corner = Literal['upper left', 'upper right', 'lower left', 'lower right']

# each corner's point in the Axes' coordinates, and how the box of scores aligns to it
_CORNERS = {
    'upper left': (0.05, 0.95, 'left', 'top'),
    'upper right': (0.95, 0.95, 'right', 'top'),
    'lower left': (0.05, 0.05, 'left', 'bottom'),
    'lower right': (0.95, 0.05, 'right', 'bottom'),
}

# =====================================================================================
# pieces of a plot
# =====================================================================================


def draw_lines(
    ax: Axes,
    x: np.ndarray,  # (k,)
    columns: np.ndarray,  # (k, p)
    names: list[str] | None,
) -> None:
    """Draws each column against x. A column that is NaN everywhere belongs to an absent
    parameter and is left out.
    """
    for column in range(columns.shape[1]):
        values = columns[:, column]  # (k,)
        if np.all(np.isnan(values)):
            continue
        label, color = _resolve_column(column, names)
        ax.plot(x, values, label=label, color=color, **LINE)


def draw_steps(
    ax: Axes,
    columns: np.ndarray,  # (b, p)
    names: list[str] | None,
) -> None:
    """Draws the empirical cumulative distribution function (ECDF) of each column's present
    values. A column that is NaN everywhere belongs to an absent parameter and is left out.
    """
    for column in range(columns.shape[1]):
        values = columns[:, column]  # (b,)
        present = values[~np.isnan(values)]
        if not present.size:
            continue
        label, color = _resolve_column(column, names)
        ax.ecdf(present, label=label, color=color, **LINE)


def draw_scatter(
    ax: Axes,
    x: np.ndarray,  # (b, p)
    y: np.ndarray,  # (b, p)
    names: list[str] | None,
) -> None:
    """Draws each column of y against the same column of x. A pair with a NaN is left out, and
    so is a column without a complete pair.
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


def style(ax: Axes, xlabel: str, ylabel: str) -> None:
    """Sets a grid behind the data, hides the top and right spines, leaves a margin around the data
    and labels the axes.
    """
    ax.grid(True, alpha=0.8)
    ax.set_axisbelow(True)
    # ax.ecdf pins the y-axis to [0, 1], so the limits are read again with a margin that keeps
    # its first and last steps off the frame
    ax.use_sticky_edges = False
    ax.autoscale_view()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def set_decimal_ticks(axis: Axis) -> None:
    """Puts the ticks of a log scale at 1, 2 and 5 times a power of ten, written as decimals,
    since the default labels overlap within a decade or two.
    """
    axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(StrMethodFormatter('{x:g}'))
    axis.set_minor_formatter(NullFormatter())


def draw_ecdf(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    ecdf: np.ndarray,  # (g, p)
    names: list[str] | None,
    delta: bool,
    bands: tuple[np.ndarray, np.ndarray] | None = None,  # (g, k) each
) -> None:
    """Draws each column's ECDF against the grid of fractional ranks, inside the lower and upper
    edges of the bands if given, as its difference from the uniform's CDF if `delta`.
    """
    if delta:
        shift = grid  # (g,)
        diagonal = (0, 0)
        ylabel = 'Δ ECDF'
    else:
        shift = np.zeros_like(grid)  # (g,)
        diagonal = (0, 1)
        ylabel = 'ECDF'
    draw_lines(ax, grid, ecdf - shift[:, None], names)
    if bands is not None:
        lower, upper = bands
        for band in range(lower.shape[1]):
            edges = (lower[:, band] - shift, upper[:, band] - shift)
            ax.fill_between(grid, *edges, color='grey', alpha=0.15, linewidth=0)
    ax.plot((0, 1), diagonal, **GUIDE)
    ax.set_xlim(-0.02, 1.02)
    style(ax, 'Fractional Rank', ylabel)


def annotate(ax: Axes, annotations: dict[str, float] | None, corner: Corner) -> None:
    """Writes one `name = value` line per score in a box at the corner given."""
    if annotations is None:
        return
    x, y, horizontal, vertical = _CORNERS[corner]
    lines = [f'{name} = {value:.3f}' for name, value in annotations.items()]
    box = {'boxstyle': _build_box, 'facecolor': (1, 1, 1, 0.7), 'edgecolor': (0, 0, 0, 0.15)}
    ax.text(
        x,
        y,
        '\n'.join(lines),
        transform=ax.transAxes,
        horizontalalignment=horizontal,
        verticalalignment=vertical,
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
    return label, _PALETTE[column % len(_PALETTE)]
