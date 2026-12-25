"""plotting/layout.py defines the grid that compares methods by kinds of plot, and its legend.

The cells of one kind share their axes, so the methods read on one scale. The grid is laid out
compressed, which closes the gaps that square cells leave between them, and each method's name
stands left of the y label of its first cell, so the plots may label their own axes without
overwriting it.

contents:
---------
comparison   lays out a grid of methods by kinds of plot
legend       adds one legend beside the grid, holding each label once
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# =====================================================================================
# the grid
# =====================================================================================

# the side of a square cell in inches
_CELL = 4

# the resolution on screen and in a raster file
_DPI = 300

# the space in inches left and right of each cell, which also sets the gap to the legend
_PADDING = 0.1


def comparison(methods: list[str], kinds: list[str]) -> tuple[Figure, np.ndarray]:
    """Returns a figure and its axes, a cell per method and kind, with the kinds as titles on top
    and the methods' names on the left. The caller fills each cell with a plot, e.g.
    `posterior_pit`.
    """
    figure, axes = plt.subplots(
        len(methods),
        len(kinds),
        figsize=(_CELL * len(kinds), _CELL * len(methods)),
        dpi=_DPI,
        layout='compressed',
        squeeze=False,
        subplot_kw={'box_aspect': 1},
    )
    figure.get_layout_engine().set(w_pad=_PADDING)
    for ax, kind in zip(axes[0], kinds):
        ax.set_title(kind)
    # the name is placed against the y label when the figure is rendered, after a cell has set it,
    # and set larger, in bold and grey, so it never reads as a second y label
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
            fontsize='x-large',
            fontweight='bold',
            color='0.4',
        )
    # shared one by one, since subplots' own sharing would hide the tick labels of inner cells
    for cells in axes.T:
        for ax in cells[1:]:
            ax.sharex(cells[0])
            ax.sharey(cells[0])
    return figure, axes  # (methods, kinds)


# =====================================================================================
# the legend
# =====================================================================================


def legend(figure: Figure) -> None:
    """Adds one legend beside the grid that holds each label of its axes once, by its first
    handle.
    """
    handles = {}
    for ax in figure.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
    box = figure.legend(
        list(handles.values()),
        list(handles),
        loc='outside right center',
        fontsize='large',
    )
    # the points' alpha would wash out their markers, and the legend's handles are its own copies
    for handle in box.legend_handles:
        handle.set_alpha(1)
