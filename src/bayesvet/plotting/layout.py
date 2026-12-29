"""plotting/layout.py defines the plot grid that compares inference methods, the grid that pairs the
parameters of one posterior, and the legend of a grid.

In a comparison, Axes per column are on the same scale for comparability, and each method's name is
left of the y label of its first cell. Both grids are compressed to reduce whitespace between plots.

contents:
---------
comparison   lays out a grid with inference methods as rows and the caller's titles as columns
pair_grid    lays out a grid with one row and one column per present parameter
legend       adds one common legend below or beside the grid
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from bayesvet.plotting import look
from bayesvet.utils import find_absent_in_draws

# =====================================================================================
# the grids
# =====================================================================================

# the side of a square cell in inches
_CELL_SIZE = 4

# the resolution on screen and in a raster file
_DPI = 300

# the space in inches around each cell, which also sets the gap to the legend beside or below
_PADDING = 0.1


def comparison(methods: list[str], titles: list[str]) -> tuple[Figure, np.ndarray]:
    """Returns an empty figure and its axes. Grid rows correspond to inference methods, grid columns
    correspond to evaluations (named by `titles`). The caller later fills each cell with a plot
    (e.g. `posterior_pit`).

    The texts of the grid take sizes for a figure shrunk to the column of a paper. To scale all of
    them, a caller builds the grid, fills it and adds the legend inside
    `plt.rc_context({'font.size': ...})`. The figure keeps these sizes once the context closes. The
    same context sizes a single part by its rc key: `axes.titlesize` for the titles,
    `axes.labelsize` for the axis labels, `xtick.labelsize` and `ytick.labelsize` for the tick
    labels, `legend.fontsize` for the legend and `figure.labelsize` for the method names.
    """
    figure, axes = _build_grid(len(methods), len(titles))
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=look.resolve_font_size('axes.titlesize'))
    # place the method name left of the y label once the figure is drawn (the caller sets the y
    # label later, when filling the cell). Set the name in bold and gray (so it never reads as a
    # second y label), sized by `figure.labelsize` (matplotlib's key for the labels of a whole
    # figure)
    for ax, method in zip(axes[:, 0], methods):
        ax.annotate(
            method,
            xy=(0, 0.5),
            xycoords=ax.yaxis.label,
            xytext=(-8, 0),
            textcoords='offset points',
            rotation=90,
            horizontalalignment='right',
            verticalalignment='center',
            fontsize=look.resolve_font_size('figure.labelsize'),
            fontweight='bold',
            color='0.4',
        )
    # share the x- and y-axis within each column by hand (`sharex='col'` of `plt.subplots` hides
    # the x tick labels of the upper rows)
    for column in axes.T:
        for ax in column[1:]:
            ax.sharex(column[0])
            ax.sharey(column[0])
    return figure, axes  # (methods, titles)


def _build_grid(
    rows: int,
    columns: int,
    sharex: Literal['none', 'col'] = 'none',
    sharey: Literal['none', 'row'] = 'none',
) -> tuple[Figure, np.ndarray]:
    """Returns an empty figure and its square cells."""
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(_CELL_SIZE * columns, _CELL_SIZE * rows),
        dpi=_DPI,
        layout='compressed',
        squeeze=False,
        sharex=sharex,
        sharey=sharey,
        subplot_kw={'box_aspect': 1},
    )
    figure.get_layout_engine().set(w_pad=_PADDING, h_pad=_PADDING)
    return figure, axes  # (rows, columns)


def pair_grid(
    draws: np.ndarray,  # (s, p)
) -> tuple[Figure, np.ndarray]:
    """Returns an empty figure and its axes for the `posterior_pairs` of a single dataset, with one
    row and one column per present parameter. The cells of a column share their x-axis, and the
    cells of a row share their y-axis. Thus, only the outer cells have tick labels. The font sizes
    work as in `comparison`.
    """
    present = np.count_nonzero(~find_absent_in_draws(draws[None]))
    figure, axes = _build_grid(present, present, sharex='col', sharey='row')
    # align the names of the rows (their tick labels differ in width)
    figure.align_ylabels(axes[:, 0])
    return figure, axes  # (present, present)


# =====================================================================================
# the legend
# =====================================================================================

# the diameter of a legend dot per point of the legend's font size
_DOT_DIAMETER = 0.7

# the width of a legend line per point of the legend's font size
_LINE_WIDTH = 0.2


def legend(
    figure: Figure,
    title: str | None = None,
    position: Literal['below', 'right'] = 'below',
) -> None:
    """Adds one common legend that holds each label once with its first handle (under the `title`,
    if given). The legend sits below the grid with its labels in one row (or beside the grid with
    `position='right'`). The figure grows by the legend, so that the cells keep their size.
    """
    handles = {}
    for ax in figure.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
    fontsize = look.resolve_font_size('legend.fontsize')
    entries = (list(handles.values()), list(handles))
    style = {'fontsize': fontsize, 'title': title, 'title_fontsize': fontsize}
    match position:
        case 'below':
            # `_place_below` anchors the legend and leaves the padding around it
            box = figure.legend(
                *entries, loc='upper center', ncols=len(handles), borderaxespad=0, **style
            )
            _place_below(figure, box)
        case 'right':
            box = figure.legend(*entries, loc='outside right center', **style)
            _make_room_beside(figure, box)
    # make the dots and lines opaque in the legend alone (its handles are copies) and grow them with
    # the legend's text (a scatter's size is an area). The patch of a band or a violin keeps its
    # alpha, so that it looks like the fill it names
    size = box.prop.get_size_in_points()
    for handle in box.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_alpha(1)
            handle.set_sizes([(_DOT_DIAMETER * size) ** 2])
        if isinstance(handle, Line2D | LineCollection):
            handle.set_alpha(1)
            handle.set_linewidth(_LINE_WIDTH * size)


def _place_below(figure: Figure, box: Legend) -> None:
    """Heightens the figure by a band below the grid and places the legend in that band. The legend
    sits two paddings below the lowest labels and is centered on the cells (e.g. on the middle
    column of three), so that the method names left of the grid don't pull it aside.
    """
    width, height = figure.get_size_inches()
    legend_width, legend_height = (
        box.get_window_extent(figure.canvas.get_renderer()).size / figure.dpi
    )
    # the legend with a cell's padding on every side, so that it fits inside the figure
    band = legend_height + 2 * _PADDING
    width = max(width, legend_width + 2 * _PADDING)
    height = height + band
    figure.set_size_inches(width, height)
    # the grid fills the figure above the band (its cells take their positions once drawn)
    figure.get_layout_engine().set(rect=(0, band / height, 1, 1 - band / height))
    figure.draw_without_rendering()
    positions = [ax.get_position() for ax in figure.axes]
    left = min(position.x0 for position in positions)
    right = max(position.x1 for position in positions)
    center = (left + right) / 2
    # a legend wider than the cells stays inside the figure
    half_width = (legend_width / 2 + _PADDING) / width
    center = min(max(center, half_width), 1 - half_width)
    # measure the gap from the lowest labels (square cells may leave spare height above the band)
    renderer = figure.canvas.get_renderer()
    labels_bottom = min(ax.get_tightbbox(renderer).y0 for ax in figure.axes) / figure.bbox.height
    top = labels_bottom - 2 * _PADDING / height
    box.set_bbox_to_anchor((center, top), transform=figure.transFigure)


def _make_room_beside(figure: Figure, box: Legend) -> None:
    """Widens the figure by the legend beside the grid, so that the cells keep their size (and
    heightens it for a legend taller than the figure).
    """
    width, height = figure.get_size_inches()
    legend_width, legend_height = (
        box.get_window_extent(figure.canvas.get_renderer()).size / figure.dpi
    )
    figure.set_size_inches(width + legend_width, max(height, legend_height + 2 * _PADDING))
