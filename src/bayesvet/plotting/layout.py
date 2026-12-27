"""plotting/layout.py defines the plot grid that compares inference methods, and the grid's legend.

Axes per column are on the same scale for comparability. The grid is compressed
to reduce whitespace between plots. Each method's name is left of the y label of its first cell.

contents:
---------
comparison   lays out a grid with inference methods as rows and the caller's titles as columns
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

# =====================================================================================
# the grid
# =====================================================================================

# the side of a square cell in inches
_CELL = 4

# the resolution on screen and in a raster file
_DPI = 300

# the space in inches around each cell, which also sets the gap to the legend beside or below
_PADDING = 0.1

# a legend dot's diameter per point of the legend's font size, as in MetaBeta's comparison figure
_DOT = 0.7

# a legend line's width per point of the legend's font size
_LINE = 0.2


def comparison(methods: list[str], titles: list[str]) -> tuple[Figure, np.ndarray]:
    """Returns an empty figure and its axes. Grid rows correspond to inference methods, grid columns
    correspond to evaluations (named by `titles`). The caller later fills each cell with a plot
    (e.g. `posterior_pit`).

    Its texts take sizes for a figure shrunk to a paper's column. A caller scales them all by
    building and filling the grid inside `plt.rc_context({'font.size': ...})`, which the figure
    keeps once the context closes. The same context sizes one part by its key: `axes.titlesize`
    and `axes.labelsize`, `xtick.labelsize` and `ytick.labelsize`, `legend.fontsize` for the legend
    and `figure.labelsize` for the method names.
    """
    figure, axes = plt.subplots(
        len(methods),
        len(titles),
        figsize=(_CELL * len(titles), _CELL * len(methods)),
        dpi=_DPI,
        layout='compressed',
        squeeze=False,
        subplot_kw={'box_aspect': 1},
    )
    figure.get_layout_engine().set(w_pad=_PADDING, h_pad=_PADDING)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=look.resolve_font_size('axes.titlesize'))
    # the method name is placed against the y label when the figure is rendered
    # it's set in bold and grey (so it never reads as a second y label), at the size matplotlib
    # gives a figure's row and column labels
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
    # shared by hand, since subplots' sharex='col' hides the upper rows' x tick labels
    for column in axes.T:
        for ax in column[1:]:
            ax.sharex(column[0])
            ax.sharey(column[0])
    return figure, axes  # (methods, titles)


# =====================================================================================
# the legend
# =====================================================================================


def legend(
    figure: Figure,
    title: str | None = None,
    position: Literal['below', 'right'] = 'below',
) -> None:
    """Adds one common legend that holds each label once, with its first handle, under the `title`
    if given: below the grid with its labels in one row, or beside it with `position='right'`. The
    figure grows by the legend, so that the cells keep their size.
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
            # anchored by `_place_below`, which leaves the padding around it
            box = figure.legend(
                *entries, loc='upper center', ncols=len(handles), borderaxespad=0, **style
            )
            _place_below(figure, box)
        case 'right':
            box = figure.legend(*entries, loc='outside right center', **style)
            _make_room_beside(figure, box)
    # opaque symbols in the legend alone, since its handles are copies, and symbols that grow with
    # the legend's text (a scatter's size is an area)
    size = box.prop.get_size_in_points()
    for handle in box.legend_handles:
        handle.set_alpha(1)
        if isinstance(handle, PathCollection):
            handle.set_sizes([(_DOT * size) ** 2])
        if isinstance(handle, Line2D | LineCollection):
            handle.set_linewidth(_LINE * size)


def _place_below(figure: Figure, box: Legend) -> None:
    """Heightens the figure by a band below the grid, and places the legend in it, two paddings
    below the lowest labels and centered on the cells (on the middle column of three), so that the
    method names left of the grid don't pull it aside.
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
    # the grid fills the figure above the band, and its cells take their positions once drawn
    figure.get_layout_engine().set(rect=(0, band / height, 1, 1 - band / height))
    figure.draw_without_rendering()
    positions = [ax.get_position() for ax in figure.axes]
    left = min(position.x0 for position in positions)
    right = max(position.x1 for position in positions)
    center = (left + right) / 2
    # a legend wider than the cells stays inside the figure
    half = (legend_width / 2 + _PADDING) / width
    center = min(max(center, half), 1 - half)
    # square cells may leave the grid spare height, which would widen the gap above the band
    renderer = figure.canvas.get_renderer()
    labels = min(ax.get_tightbbox(renderer).y0 for ax in figure.axes) / figure.bbox.height
    top = labels - 2 * _PADDING / height
    box.set_bbox_to_anchor((center, top), transform=figure.transFigure)


def _make_room_beside(figure: Figure, box: Legend) -> None:
    """Widens the figure by the legend beside the grid, so that the cells keep their size."""
    width, height = figure.get_size_inches()
    legend_width, legend_height = (
        box.get_window_extent(figure.canvas.get_renderer()).size / figure.dpi
    )
    figure.set_size_inches(width + legend_width, max(height, legend_height + 2 * _PADDING))
