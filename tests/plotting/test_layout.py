"""The seams of the layout: the grid that `comparison` returns and the legend that `legend`
adds beside it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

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


def test_a_filled_grid_labels_each_columns_x_axis_on_its_bottom_row_only() -> None:
    """The rows of a column share their x-axis, so an upper row's x label would repeat the bottom
    row's and take room from the cells. The tick labels stay, so a method's cell reads on its own.
    """
    figure, axes = plotting.comparison(METHODS, ['Recovery'])
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    for ax in axes[:, 0]:
        plotting.recovery_from_scores(ax, ground_truth, ground_truth)
    figure.canvas.draw()
    assert [ax.get_xlabel() for ax in axes[:, 0]] == ['', 'Ground Truth']
    assert _read_x_tick_labels(axes[0, 0]) == _read_x_tick_labels(axes[1, 0])


def test_a_filled_grid_labels_a_rows_repeated_y_axis_in_its_first_column_only() -> None:
    """Each column plots one parameter's marginals, whose y labels would repeat across the row.
    The cells are filled right to left, so the label stays on the leftmost whatever the order.
    """
    _, axes = plotting.comparison(METHODS, ['β', 'σ'])
    rng = np.random.default_rng(1)
    for row in axes:
        for ax in reversed(row):
            plotting.marginal(ax, rng.normal(size=30), rng.normal(size=30))
    assert [[ax.get_ylabel() for ax in row] for row in axes] == [['ECDF over Draws', '']] * 2


def test_a_filled_grid_keeps_the_y_labels_of_a_row_that_differ() -> None:
    """The columns of a panel's grid plot different scores, each named on its y-axis."""
    _, axes = plotting.comparison(['NUTS'], ['Recovery', 'Location and scale'])
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    plotting.recovery_from_scores(axes[0, 0], ground_truth, ground_truth)
    plotting.location_scale_from_scores(axes[0, 1], ground_truth, np.exp(ground_truth))
    assert [ax.get_ylabel() for ax in axes[0]] == ['Estimate', 'Sigma Ratio']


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


def _build_filled_grid(size: float) -> Figure:
    """A grid of two methods with two filled cells each, a box of scores and the legend, built
    inside an rc context of the given font size.
    """
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    with plt.rc_context({'font.size': size}):
        figure, axes = plotting.comparison(METHODS, ['Coverage', 'Recovery'])
        for row in axes:
            plotting.coverage_from_scores(row[0], shares, LEVELS, annotations={'ECE': 0.01})
            plotting.recovery_from_scores(row[1], ground_truth, ground_truth)
        plotting.legend(figure)
    return figure


def _read_font_sizes(figure: Figure) -> set[float]:
    """The sizes of every visible text, read once the figure is drawn."""
    figure.canvas.draw()
    texts = [text for text in figure.findobj(Text) if text.get_visible() and text.get_text()]
    return {text.get_fontsize() for text in texts}


def test_every_text_of_a_filled_grid_follows_the_font_size_of_its_rc_context() -> None:
    """A caller who shrinks a grid to a paper's column scales its titles, method names, axis
    labels, ticks, boxes and legend in one line, also when the figure is drawn after the context
    closes, as when it is saved.
    """
    large = _read_font_sizes(_build_filled_grid(20))
    default = _read_font_sizes(_build_filled_grid(10))
    assert large == {2 * size for size in default}


def test_the_boxes_the_legend_and_the_row_names_follow_their_own_rc_keys() -> None:
    """A paper's figure sizes them apart (e.g. the legend larger than the boxes) through the keys
    matplotlib names for each, also when the figure is drawn after the context closes.
    """
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    sizes = {'font.size': 15, 'legend.fontsize': 20, 'figure.labelsize': 22}
    with plt.rc_context(sizes):
        figure, axes = plotting.comparison(METHODS, ['Coverage'])
        for ax in axes[:, 0]:
            plotting.coverage_from_scores(ax, shares, LEVELS, ['α', 'β'], annotations={'ECE': 0.01})
        plotting.legend(figure)
    figure.canvas.draw()
    (method, box) = axes[0, 0].texts
    assert method.get_fontsize() == 22
    assert box.get_fontsize() == 15
    assert [text.get_fontsize() for text in figure.legends[0].get_texts()] == [20, 20]
