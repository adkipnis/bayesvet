"""The seams of the layout: the grid that `comparison` returns and the legend that `legend`
adds beside it.
"""

from __future__ import annotations

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from bayesvet import plotting
from bayesvet.plotting import look

METHODS = ['NUTS', 'ADVI']
TITLES = ['Coverage', 'SBC', 'Recovery']
LEVELS = np.array([0.5, 0.9])  # (levels,)


def _read_x_tick_labels(ax: Axes) -> list[str]:
    return [label.get_text() for label in ax.get_xticklabels() if label.get_visible()]


def _read_alphas(handles: list[Artist]) -> list[float | None]:
    return [handle.get_alpha() for handle in handles]


def test_comparison_titles_the_columns_and_names_the_rows_by_method() -> None:
    _, axes = plotting.comparison(METHODS, TITLES)
    assert [ax.get_title() for ax in axes[0]] == TITLES
    assert [ax.get_title() for ax in axes[1]] == ['', '', '']
    assert [ax.texts[0].get_text() for ax in axes[:, 0]] == METHODS


def test_comparison_shares_the_axes_of_each_column() -> None:
    """The methods of one column read on one scale, so a small departure never looks as large as
    a big one.
    """
    _, axes = plotting.comparison(METHODS, TITLES)
    axes[0, 0].plot([0, 1], [0, 1])
    axes[1, 0].plot([0, 3], [0, 2])
    assert axes[0, 0].get_xlim() == axes[1, 0].get_xlim()
    assert axes[0, 0].get_ylim() == axes[1, 0].get_ylim()
    assert axes[0, 1].get_ylim() != axes[0, 0].get_ylim()


def test_comparison_keeps_the_x_tick_labels_of_the_upper_rows() -> None:
    """Sharing through `plt.subplots(sharex='col')` would hide them, so a method's cell could not
    be read without the bottom row.
    """
    figure, axes = plotting.comparison(METHODS, ['Coverage'])
    figure.canvas.draw()
    assert _read_x_tick_labels(axes[0, 0]) == _read_x_tick_labels(axes[1, 0])


def test_legend_holds_each_label_of_the_grid_once() -> None:
    """Both methods plot the same parameters, and the second leaves parameter 1 out as absent."""
    figure, axes = plotting.comparison(METHODS, ['Coverage'])
    full = np.tile(LEVELS[:, None], (1, 3))  # (levels, p)
    partial = full.copy()
    partial[:, 1] = np.nan
    plotting.coverage_from_scores(axes[0, 0], full, LEVELS, names=['α', 'β', 'σ'])
    plotting.coverage_from_scores(axes[1, 0], partial, LEVELS, names=['α', 'β', 'σ'])
    plotting.legend(figure)
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ['α', 'β', 'σ']


def test_legend_makes_its_handles_opaque_and_leaves_the_plots_alone() -> None:
    """A faint handle is hard to match to its line, while the lines stay translucent, so that
    overlapping ones still show.
    """
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    plotting.coverage_from_scores(axes[0, 0], shares, LEVELS, names=['α', 'β'])
    plotting.legend(figure)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    assert _read_alphas(figure.legends[0].legend_handles) == [1, 1]
    assert _read_alphas(handles) == [look.LINE['alpha'], look.LINE['alpha']]
