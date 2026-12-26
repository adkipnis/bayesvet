"""plotting/look.py defines aesthetic conventions for BayesVet's plots.

Unlike a matplotlib style sheet, which changes the global rcParams, these conventions apply only
to the Axes of a plot. This way, a caller's other figures keep their look.

contents:
---------
LINE                the line style of scores and draws
POSTERIOR_COLOR     the color of a posterior and its predictive
PRIOR_COLOR         the color of a prior and its predictive
BAND_COLORS         the colors of the bands, by label
SHADE               the style of a shaded region
GUIDE               the line style of an ideal method
GRID_POINTS         the points of each density's grid
Corner              the corners where the box of scores may sit
resolve_font_size   the font size of a part of a plot, the caller's or BayesVet's
plot_lines          plots each column against x as a line
plot_steps          plots the ECDF of each column as steps
plot_scatter        plots each column of y against that of x as points
style_axes          sets the grid, the spines, the margins and the axis labels
set_decimal_ticks   writes the ticks of a log scale as decimals
plot_ecdf           plots each column's ECDF against the fractional ranks (optionally inside bands)
annotate            writes the caller's scores in a box in the specified corner
"""

from __future__ import annotations

import math
from operator import itemgetter
from typing import Literal

import numpy as np
from matplotlib import rcParams, rcParamsDefault
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.patches import BoxStyle
from matplotlib.path import Path
from matplotlib.ticker import (
    Locator,
    LogLocator,
    MultipleLocator,
    NullFormatter,
    StrMethodFormatter,
)

# =====================================================================================
# colors, line styles and corners
# =====================================================================================

# tab10's colors, then tab20's light shades, then 12 more pastels of the same lightness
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

# the lines of the scores and the draws (e.g. one per parameter)
LINE = {'linewidth': 3, 'alpha': 0.85}

# MetaBeta's colors of a posterior and its prior, also of their predictives
POSTERIOR_COLOR = 'darkgreen'
PRIOR_COLOR = 'steelblue'

# the colors of the first and second band labels, and of every unlabeled band
BAND_COLORS = ['grey', 'steelblue']

# a shaded region (e.g. a band or an interval), light enough for the lines over it
SHADE = {'alpha': 0.15, 'linewidth': 0}

# the dashed grey lines of an ideal method (e.g. the diagonal of perfect coverage), plotted below
# the scores
GUIDE = {'linestyle': '--', 'color': 'grey', 'linewidth': 2, 'alpha': 0.5, 'zorder': 1}

# the points of each density's grid, ArviZ's default for its KDE
GRID_POINTS = 512

# the corners of an Axes, as matplotlib names them
Corner = Literal['upper left', 'upper right', 'lower left', 'lower right']

# the anchor of each corner in Axes coordinates, and how the box of scores aligns to it
_CORNERS = {
    'upper left': (0.05, 0.95, 'left', 'top'),
    'upper right': (0.95, 0.95, 'right', 'top'),
    'lower left': (0.05, 0.05, 'left', 'bottom'),
    'lower right': (0.95, 0.05, 'right', 'bottom'),
}

# =====================================================================================
# font sizes
# =====================================================================================
# a grid of 4-inch cells shrinks to a paper's column, where matplotlib's 10 pt prints at a few
# points, so the plots set larger sizes of their own, with the titles and labels well above the
# ticks

# the font size of each part at matplotlib's default font.size of 10 pt, by the rc key that sizes it
_FONT_SIZES = {
    'axes.titlesize': 19,
    'axes.labelsize': 19,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 19,
    'figure.labelsize': 22,  # the method names of `comparison`'s grid
}

# the font size of the box of scores at 10 pt, which no rc key sizes
_BOX_SIZE = 12


def resolve_font_size(key: str) -> float | str:
    """Returns the font size of the part that the rc `key` sizes: the caller's where an rc context
    or a style sets the key, else BayesVet's, scaled by font.size.
    """
    if rcParams[key] != rcParamsDefault[key]:
        return rcParams[key]
    return _scale_font_size(_FONT_SIZES[key])


def _scale_font_size(size: float) -> float:
    """Returns a size chosen at matplotlib's default font.size, scaled by the current one."""
    return size * rcParams['font.size'] / rcParamsDefault['font.size']


# =====================================================================================
# pieces of a plot
# =====================================================================================


def plot_lines(
    ax: Axes,
    x: np.ndarray,  # (g,)
    columns: np.ndarray,  # (g, p)
    names: list[str] | None,
    colors: list[str] | None,
) -> None:
    """Plots each column against `x`. A column that is NaN everywhere (e.g. of an absent
    parameter) is left out.
    """
    for j in range(columns.shape[1]):
        values = columns[:, j]  # (g,)
        if np.all(np.isnan(values)):
            continue
        label, color = _resolve_column(j, names, colors)
        ax.plot(x, values, label=label, color=color, **LINE)


def plot_steps(
    ax: Axes,
    columns: np.ndarray,  # (b, p)
    names: list[str] | None,
    colors: list[str] | None,
) -> None:
    """Plots the empirical cumulative distribution function (ECDF) of the present values in each
    column. A column that is NaN everywhere (e.g. of an absent parameter) is left out.
    """
    for j in range(columns.shape[1]):
        values = columns[:, j]  # (b,)
        present = values[~np.isnan(values)]
        if not present.size:
            continue
        label, color = _resolve_column(j, names, colors)
        ax.ecdf(present, label=label, color=color, **LINE)


def plot_scatter(
    ax: Axes,
    x: np.ndarray,  # (b, p)
    y: np.ndarray,  # (b, p)
    names: list[str] | None,
    colors: list[str] | None,
) -> None:
    """Plots each column of `y` against the same column of `x`.
    A pair with a NaN is left out, and so is a column without a complete pair.
    """
    complete = ~np.isnan(x) & ~np.isnan(y)  # (b, p)
    for j in range(x.shape[1]):
        paired = complete[:, j]  # (b,)
        if not paired.any():
            continue
        label, color = _resolve_column(j, names, colors)
        # rasterize the points, so that many datasets don't bloat a PDF
        # (the axes and the text stay vector)
        ax.scatter(
            x[paired, j],
            y[paired, j],
            s=50,
            color=color,
            alpha=0.4,
            linewidths=0,
            label=label,
            rasterized=True,
        )


def style_axes(ax: Axes, xlabel: str, ylabel: str) -> None:
    """Sets a grid behind the data, hides the top and right spines, leaves a margin around the data
    and labels the axes. In a grid (e.g. `comparison`'s), a label shows once among the cells that
    repeat it: an x label on the lowest cell of its column, a y label on the leftmost of its row.
    A linear y-axis ticks about as densely as the x-axis, so that the grid's cells are about square.
    """
    ax.grid(True, alpha=0.8)
    ax.set_axisbelow(True)
    # keep the first and last steps of ax.ecdf off the frame (it pins the y-axis to [0, 1])
    ax.use_sticky_edges = False
    ax.autoscale_view()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=resolve_font_size('axes.labelsize'))
    ax.set_ylabel(ylabel, fontsize=resolve_font_size('axes.labelsize'))
    ax.tick_params(axis='x', labelsize=resolve_font_size('xtick.labelsize'))
    ax.tick_params(axis='y', labelsize=resolve_font_size('ytick.labelsize'))
    if ax.get_yscale() == 'linear':
        ax.yaxis.set_major_locator(_SquareGridLocator())
    _drop_repeated_labels(ax)


class _SquareGridLocator(Locator):
    """Ticks a linear y-axis at the round step (1, 2 or 5 times a power of ten) whose gridlines lie
    closest to the x-axis's on screen, so that the grid's cells are about square.
    """

    def __call__(self) -> np.ndarray:
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin: float, vmax: float) -> np.ndarray:
        low, high = sorted((vmin, vmax))
        ax = self.axis.axes
        # the x-axis's spacing on screen, in data units of the y-axis
        target = self._measure_x_spacing(ax) / ax.bbox.height * (high - low)
        power = 10.0 ** math.floor(math.log10(target))
        steps = [power, 2 * power, 5 * power, 10 * power]
        step = min(steps, key=lambda candidate: abs(math.log(candidate / target)))
        return np.arange(math.ceil(low / step), math.floor(high / step) + 1) * step

    @staticmethod
    def _measure_x_spacing(ax: Axes) -> float:
        """Returns the mean distance on screen between the x-axis's ticks."""
        # the locator's ticks beyond the view count too, since a narrow log axis shows one
        ticks = ax.get_xticks()
        points = np.column_stack([ticks, np.zeros_like(ticks)])
        return float(np.mean(np.diff(ax.transData.transform(points)[:, 0])))


def _drop_repeated_labels(ax: Axes) -> None:
    """Clears each label of the grid that repeats the x label of a lower cell in its column or the
    y label of a cell further left in its row. Each filled cell checks again, so that the order in
    which a caller fills the cells doesn't matter.
    """
    spec = ax.get_subplotspec()
    if spec is None:
        return
    column = []  # (row, x-axis) of each cell of the column that shows this x label
    row = []  # (column, y-axis) of each cell of the row that shows this y label
    for other in ax.figure.axes:
        other_spec = other.get_subplotspec()
        if other_spec is None:
            continue
        if other_spec.colspan == spec.colspan and other.get_xlabel() == ax.get_xlabel():
            column += [(other_spec.rowspan.start, other.xaxis)]
        if other_spec.rowspan == spec.rowspan and other.get_ylabel() == ax.get_ylabel():
            row += [(other_spec.colspan.start, other.yaxis)]
    # the lowest cell keeps the x label, and the leftmost the y label
    lowest_first = sorted(column, key=itemgetter(0), reverse=True)
    leftmost_first = sorted(row, key=itemgetter(0))
    for _, axis in lowest_first[1:] + leftmost_first[1:]:
        axis.set_label_text('')


def set_decimal_ticks(axis: Axis, subs: tuple[float, ...] = (1, 2, 5)) -> None:
    """Puts the ticks of a log scale at the `subs` times a power of ten and writes them as decimals
    (the default labels overlap within a decade or two).
    """
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_major_formatter(StrMethodFormatter('{x:g}'))
    axis.set_minor_formatter(NullFormatter())


def plot_ecdf(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    ecdf: np.ndarray,  # (g, p)
    names: list[str] | None,
    colors: list[str] | None,
    delta: bool,
    bands: tuple[np.ndarray, np.ndarray, list[str | None], list[str]] | None = None,
) -> None:
    """Plots each column of `ecdf` against the `grid` of fractional ranks, inside the `bands` if
    given: their lower and upper edges (g, bands), and each band's label (None leaves it out of the
    legend) and color. A dashed line marks the CDF of the uniform distribution, and `delta=True`
    subtracts it from the curves and the bands.
    """
    if delta:
        shift = grid  # (g,)
        diagonal = (0, 0)
        ylabel = 'Δ ECDF'
    else:
        shift = np.zeros_like(grid)  # (g,)
        diagonal = (0, 1)
        ylabel = 'ECDF'
    plot_lines(ax, grid, ecdf - shift[:, None], names, colors)
    if bands is not None:
        lower, upper, labels, band_colors = bands
        for j in range(lower.shape[1]):
            edges = (lower[:, j] - shift, upper[:, j] - shift)
            color = band_colors[j]
            ax.fill_between(grid, *edges, color=color, label=labels[j], **SHADE)
    ax.plot((0, 1), diagonal, **GUIDE)
    ax.set_xlim(-0.02, 1.02)
    # a tick every 0.2, since a small cell's automatic ticks fall to 0 and 1 alone
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    style_axes(ax, 'Fractional Rank', ylabel)


def annotate(ax: Axes, annotations: dict[str, float] | None, corner: Corner) -> None:
    """Writes one `name = value` line per score in a box in the specified corner."""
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
        fontsize=_scale_font_size(_BOX_SIZE),
        bbox=box,
    )


def _build_box(x0: float, y0: float, width: float, height: float, mutation_size: float) -> Path:
    """Returns the round box around the scores, but without the room for descenders that the font
    keeps below the last line. This way, the digits sit in the vertical center of the box.
    """
    # DejaVu Sans keeps about a quarter of its size below the baseline
    descent = 0.25 * mutation_size
    return BoxStyle.Round(pad=0.3)(x0, y0 + descent, width, height - descent, mutation_size)


# =====================================================================================
# shared steps
# =====================================================================================


def _resolve_column(j: int, names: list[str] | None, colors: list[str] | None) -> tuple[str, str]:
    """Returns the label of column j (its name, or j without `names`) and its color (the j-th of
    `colors`, or of the palette without them). This way, a parameter keeps one color in every cell
    of a grid.
    """
    label = str(j) if names is None else names[j]
    color = _PALETTE[j % len(_PALETTE)] if colors is None else colors[j]
    return label, color
