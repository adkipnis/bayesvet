"""layout.py defines the grid that compares methods by kinds of plot, and its legend.

Each row of the grid is a subfigure labeled by its method, so the cell functions may label
their own axes without overwriting the method's name.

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
CELL = 4


def comparison(methods: list[str], kinds: list[str]) -> tuple[Figure, np.ndarray]:
    """A figure and its axes (methods, kinds), with the kinds as column titles and the methods
    as row labels. The caller fills each cell with a cell function, e.g. `sbc`.
    """
    figure = plt.figure(figsize=(CELL * len(kinds), CELL * len(methods)), layout='constrained')
    rows = figure.subfigures(len(methods), 1, squeeze=False)[:, 0]
    axes = np.array([row.subplots(1, len(kinds), squeeze=False)[0] for row in rows])
    for row, method in zip(rows, methods):
        row.supylabel(method)
    for ax, kind in zip(axes[0], kinds):
        ax.set_title(kind)
    for ax in axes.flat:
        ax.set_box_aspect(1)
    return figure, axes  # (methods, kinds)


def legend(figure: Figure) -> None:
    """Draws one legend beside the grid from the labels of all its axes, each label once, by
    its first handle.
    """
    handles = {}
    for ax in figure.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
    figure.legend(list(handles.values()), list(handles), loc='outside right center')
