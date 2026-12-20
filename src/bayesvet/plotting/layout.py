"""layout.py defines the grid that compares methods by kinds of plot, and its legend.

The cells of a column share their axes, so the methods read on one scale. The grid is laid out
compressed, which closes the gaps that square cells leave between rows, and each method's name
stands left of the y label of its row's first cell, so the cell functions may label their own
axes without overwriting it.

contents:
---------
comparison   lays out a grid of methods by kinds of plot
legend       draws one legend beside the grid, holding each label once
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# the side of a square cell in inches
_CELL = 4

# the resolution on screen and in a raster file
_DPI = 300

# the space in inches around each cell, which also sets the gap to the legend
_PADDING = 0.1


def comparison(methods: list[str], kinds: list[str]) -> tuple[Figure, np.ndarray]:
    """A figure and its axes (methods, kinds), with the kinds as column titles and the methods
    as row labels. The caller fills each cell with a cell function, e.g. `posterior_pit`.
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
    # the name is placed against the y label when the figure is drawn, after a cell has set it,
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
    for column in axes.T:
        for ax in column[1:]:
            ax.sharex(column[0])
            ax.sharey(column[0])
    return figure, axes  # (methods, kinds)


def legend(figure: Figure) -> None:
    """Draws one legend beside the grid from the labels of all its axes, each label once, by
    its first handle, drawn opaque.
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
