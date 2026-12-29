"""plotting/look.py defines aesthetic conventions for BayesVet's plots.

Unlike a matplotlib style sheet, which changes the global rcParams, these conventions apply only
to the Axes of a plot. This way, a caller's other figures keep their look.

contents:
---------
LINE                the line style of the scores and the draws
POSTERIOR_COLOR     the color of a posterior and its predictive
PRIOR_COLOR         the color of a prior and its predictive
REFERENCE_COLOR     the color of a reference
SHADE               the style of a shaded region
OUTER_ALPHA         the opacity of the region that holds most of a distribution
INNER_ALPHA         the opacity of the region that holds half of it
Band                the edges, label and color of a band
GUIDE               the line style of an ideal method
GRID_POINTS         the number of points on the grid of a density
Corner              the corners in which the box of scores may sit
resolve_font_size   returns the font size of a part of a plot (the caller's or BayesVet's)
plot_lines          plots each column against `x` as a line
plot_steps          plots the ECDF of each column as steps
plot_scatter        plots each column of `y` against that of `x` as points
shade_gap           shades the area between a candidate and its reference
set_round_ticks     ticks a linear axis at a round step
set_decimal_ticks   writes the ticks of a log scale as decimals
style_axes          sets the grid, spines, margins, ticks and labels of the axes
plot_ecdf           plots each ECDF against the fractional ranks (optionally inside bands)
annotate            writes the scores in a box in the specified corner
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from matplotlib import rcParams, rcParamsDefault
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import to_rgb
from matplotlib.patches import BoxStyle
from matplotlib.path import Path
from matplotlib.ticker import (
    AutoLocator,
    Locator,
    LogLocator,
    MaxNLocator,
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

# the colors of a posterior (as in MetaBeta) and of its prior, also used for their predictives
POSTERIOR_COLOR = 'darkgreen'
PRIOR_COLOR = 'darkgray'

# the color of a reference posterior (dashed over its candidate)
REFERENCE_COLOR = '#9c9c9c'

# a shaded region (e.g. a band or an interval), light enough for the lines over it
SHADE = {'alpha': 0.15, 'linewidth': 0}

# the opacity of two nested regions (e.g. those that hold 95% and 50% of a distribution)
OUTER_ALPHA = 0.25
INNER_ALPHA = 0.5

# the lower edge, upper edge, label and color of a band
# (each edge is (g,), and a label of None keeps the band out of the legend)
Band = tuple[np.ndarray, np.ndarray, str | None, str]

# the dashed lines of an ideal method (e.g. the diagonal of perfect coverage), plotted below the
# lines and points of the scores and the draws
GUIDE = {'linestyle': '--', 'color': 'gray', 'linewidth': 2, 'alpha': 0.5, 'zorder': 1}

# the number of points on the grid of a density (as in ArviZ's KDE)
GRID_POINTS = 512

# the corners of an Axes, as matplotlib names them
Corner = Literal['upper left', 'upper right', 'lower left', 'lower right']

# =====================================================================================
# font sizes
# =====================================================================================
# a grid of 4-inch cells shrinks to the column of a paper, in which matplotlib's default of 10 pt
# prints at a few points. Thus, we use larger sizes, with the titles and labels well above the ticks

# the font size of each part (named by its rc key) at matplotlib's default font.size of 10 pt
_FONT_SIZES = {
    'axes.titlesize': 19,
    'axes.labelsize': 19,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 17,
    'figure.labelsize': 22,  # the method names of `comparison`'s grid
}

# the font size of the box of scores at the same default (no rc key sets it)
_BOX_FONT_SIZE = 12


def resolve_font_size(key: str) -> float | str:
    """Returns the font size of the part that the rc `key` names. We use the size of the caller if
    an rc context or a style sheet changes the key, else that of BayesVet, scaled by font.size.
    """
    if rcParams[key] != rcParamsDefault[key]:
        return rcParams[key]
    return _scale_font_size(_FONT_SIZES[key])


def _scale_font_size(size: float) -> float:
    """Scales a size chosen at matplotlib's default font.size to the current font.size."""
    return size * rcParams['font.size'] / rcParamsDefault['font.size']


# =====================================================================================
# pieces of a plot
# =====================================================================================

# -------------------------------------------------------------------------------------
# lines, points and areas
# -------------------------------------------------------------------------------------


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
    """Plots each column of `y` against the same column of `x`. A pair with a NaN is left out,
    and so is a column without a complete pair.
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
            zorder=2,  # that of a line, above the guides
            label=label,
            rasterized=True,
        )


def shade_gap(
    ax: Axes,
    x: np.ndarray,  # (g,)
    candidate: np.ndarray,  # (g,)
    reference: np.ndarray,  # (g,)
    color: str,
    step: Literal['post'] | None = None,
) -> None:
    """Shades the area between a candidate and its reference in a light, grayish version of the
    candidate's `color`. With `step='post'`, both are constant from one point of `x` to the next.
    """
    shade = np.mean([to_rgb(color), to_rgb(REFERENCE_COLOR)], axis=0)  # (3,)
    ax.fill_between(x, candidate, reference, step=step, color=shade, alpha=0.25, linewidth=0)


# -------------------------------------------------------------------------------------
# axes
# -------------------------------------------------------------------------------------

# the round steps between the ticks of a linear axis, each times a power of ten
_ROUND_STEPS = [1, 2, 5, 10]


def set_round_ticks(axis: Axis, integer: bool = False) -> None:
    """Ticks a linear axis at a round step (only at whole numbers with `integer=True`), as
    `style_axes` ticks a linear x-axis.
    """
    # allow 7 ticks also in a small cell, in which the automatic ticks thin out (and a single tick
    # if only one whole number is in view)
    axis.set_major_locator(MaxNLocator(nbins=6, steps=_ROUND_STEPS, integer=integer, min_n_ticks=1))


def set_decimal_ticks(axis: Axis, subs: tuple[float, ...] = (1, 2, 5)) -> None:
    """Sets the ticks of a log scale to `subs` times each power of ten and writes them as decimals
    (the default labels overlap if the axis only spans a decade or two).
    """
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_major_formatter(StrMethodFormatter('{x:g}'))
    axis.set_minor_formatter(NullFormatter())


def style_axes(ax: Axes, xlabel: str, ylabel: str) -> None:
    """Sets gridlines behind the data, hides the top and right spines, leaves a margin around the
    data and labels the axes. A linear x-axis ticks at a round step, and a linear y-axis about as
    densely, so that the gridlines form squares (approximately). Ticks that the plot has already
    set are kept.

    In a grid of plots (e.g. from `comparison`), a repeated label is only kept once: an x label on
    the lowest cell of its column, a y label on the leftmost cell of its row.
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
    # only an axis without ticks of its own still has matplotlib's default locator
    if isinstance(ax.xaxis.get_major_locator(), AutoLocator):
        set_round_ticks(ax.xaxis)
    if isinstance(ax.yaxis.get_major_locator(), AutoLocator):
        ax.yaxis.set_major_locator(_SquareGridLocator())
    _drop_repeated_labels(ax)


class _SquareGridLocator(Locator):
    """Ticks a linear y-axis at a round step (1, 2 or 5 times a power of ten). We use the step with
    the spacing on screen that is closest to that of the x-axis, so that the gridlines form squares
    (approximately).
    """

    def __call__(self) -> np.ndarray:
        low, high = sorted(self.axis.get_view_interval())
        ax = self.axis.axes
        # the spacing of the x ticks as a share of the height, at most a third (a narrow log axis
        # may only show one tick, and the y-axis needs more than that)
        share = min(self._measure_x_spacing(ax) / ax.bbox.height, 1 / 3)
        spacing = share * (high - low)  # in data units of the y-axis
        power = 10.0 ** math.floor(math.log10(spacing))
        steps = [factor * power for factor in _ROUND_STEPS]
        step = min(steps, key=lambda size: abs(math.log(size / spacing)))
        return np.arange(math.ceil(low / step), math.floor(high / step) + 1) * step

    @staticmethod
    def _measure_x_spacing(ax: Axes) -> float:
        """Returns the mean distance on screen between the ticks of the x-axis."""
        # include the ticks beyond the view (a narrow log axis may only show one)
        ticks = ax.get_xticks()
        points = np.column_stack([ticks, np.zeros_like(ticks)])
        return float(np.mean(np.diff(ax.transData.transform(points)[:, 0])))


def _drop_repeated_labels(ax: Axes) -> None:
    """Clears each x label that a lower cell in the same column repeats, and each y label that a
    cell further left in the same row repeats. We check this again for each filled cell, so that
    the caller can fill the cells in any order.
    """
    spec = ax.get_subplotspec()
    if spec is None:
        return
    for other in ax.figure.axes:
        other_spec = other.get_subplotspec()
        if other is ax or other_spec is None:
            continue
        if other_spec.colspan == spec.colspan and other.get_xlabel() == ax.get_xlabel():
            upper = ax if spec.rowspan.start < other_spec.rowspan.start else other
            upper.set_xlabel('')
        if other_spec.rowspan == spec.rowspan and other.get_ylabel() == ax.get_ylabel():
            right = ax if spec.colspan.start > other_spec.colspan.start else other
            right.set_ylabel('')


# -------------------------------------------------------------------------------------
# ECDF
# -------------------------------------------------------------------------------------


def plot_ecdf(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    ecdf: np.ndarray,  # (g, p)
    names: list[str] | None,
    colors: list[str] | None,
    delta: bool,
    bands: Sequence[Band] = (),
) -> None:
    """Plots each column of `ecdf` against the `grid` of fractional ranks (inside the `bands`, if
    given). A dashed line marks the CDF of the uniform distribution. With `delta=True`, we subtract
    this CDF from everything in the plot.
    """
    if delta:
        shift = grid  # (g,)
        uniform = (0, 0)
        ylabel = 'Δ ECDF'
    else:
        shift = np.zeros_like(grid)  # (g,)
        uniform = (0, 1)
        ylabel = 'ECDF'
    plot_lines(ax, grid, ecdf - shift[:, None], names, colors)
    for lower, upper, label, color in bands:
        ax.fill_between(grid, lower - shift, upper - shift, color=color, label=label, **SHADE)
    ax.plot((0, 1), uniform, **GUIDE)
    ax.set_xlim(-0.02, 1.02)
    style_axes(ax, 'Fractional Rank', ylabel)


# -------------------------------------------------------------------------------------
# box of scores
# -------------------------------------------------------------------------------------

# the anchor of each corner in Axes coordinates and the alignment of the box of scores to it
_CORNERS = {
    'upper left': (0.05, 0.95, 'left', 'top'),
    'upper right': (0.95, 0.95, 'right', 'top'),
    'lower left': (0.05, 0.05, 'left', 'bottom'),
    'lower right': (0.95, 0.05, 'right', 'bottom'),
}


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
        fontsize=_scale_font_size(_BOX_FONT_SIZE),
        bbox=box,
    )


def _build_box(x0: float, y0: float, width: float, height: float, mutation_size: float) -> Path:
    """Returns a box with round corners around the scores, but without the room for descenders below
    the last line. This way, the digits are vertically centered in the box.
    """
    # the room for descenders in DejaVu Sans, about a quarter of the font size
    descent = 0.25 * mutation_size
    return BoxStyle.Round(pad=0.3)(x0, y0 + descent, width, height - descent, mutation_size)


# =====================================================================================
# shared steps
# =====================================================================================


def _resolve_column(j: int, names: list[str] | None, colors: list[str] | None) -> tuple[str, str]:
    """Returns the name and color of column j (without `names`, its index, and without `colors`, its
    color in the palette). Both depend only on j, so a parameter keeps its color in every cell of a
    grid (also where another parameter is absent).
    """
    label = str(j) if names is None else names[j]
    color = _PALETTE[j % len(_PALETTE)] if colors is None else colors[j]
    return label, color
