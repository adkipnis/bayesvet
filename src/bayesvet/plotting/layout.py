"""plotting/layout.py defines the plot grid that compares inference methods, and the grid's legend.

Axes per column are on the same scale for comparability. The grid is compressed
to reduce whitespace between plots. Each method's name is left of the y label of its first cell.

contents:
---------
comparison   lays out a grid with inference methods as rows and the caller's titles as columns
legend       adds one common legend beside the grid
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from bayesvet.plotting import look

# =====================================================================================
# the grid
# =====================================================================================

# the side of a square cell in inches
_CELL = 4

# the resolution on screen and in a raster file
_DPI = 300

# the space in inches left and right of each cell, which also sets the gap to the legend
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
    figure.get_layout_engine().set(w_pad=_PADDING)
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


def legend(figure: Figure, title: str | None = None) -> None:
    """Adds one common legend beside the grid that holds each label once, with its first handle,
    under the `title` if given.
    """
    handles = {}
    for ax in figure.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
    fontsize = look.resolve_font_size('legend.fontsize')
    box = figure.legend(
        list(handles.values()),
        list(handles),
        loc='outside right center',
        fontsize=fontsize,
        title=title,
        title_fontsize=fontsize,
    )
    # opaque symbols in the legend alone, since its handles are copies, and symbols that grow with
    # the legend's text (a scatter's size is an area)
    size = box.prop.get_size_in_points()
    for handle in box.legend_handles:
        handle.set_alpha(1)
        if isinstance(handle, PathCollection):
            handle.set_sizes([(_DOT * size) ** 2])
        if isinstance(handle, Line2D | LineCollection):
            handle.set_linewidth(_LINE * size)
