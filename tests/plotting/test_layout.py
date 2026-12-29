"""The seams of the layout: the grids that `comparison` and `pair_grid` return and the legend that
`legend` adds below or beside them.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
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


def test_a_filled_grid_labels_each_columns_x_axis_on_its_bottom_row_only() -> None:
    """The rows of a column share their x-axis, so an upper row's x label would repeat the bottom
    row's and take room from the cells. The tick labels stay, which sharing through
    `plt.subplots(sharex='col')` would hide, so a method's cell reads on its own.
    """
    figure, axes = plotting.comparison(METHODS, ['Recovery'])
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    for ax in axes[:, 0]:
        plotting.recovery_from_scores(ax, ground_truth, ground_truth)
    figure.draw_without_rendering()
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
            plotting.marginal([ax], rng.normal(size=(30, 1)), rng.normal(size=(30, 1)))
    assert [[ax.get_ylabel() for ax in row] for row in axes] == [['ECDF over draws', '']] * 2


def test_a_filled_grid_keeps_the_y_labels_of_a_row_that_differ() -> None:
    """The columns of a panel's grid plot different scores, each named on its y-axis."""
    _, axes = plotting.comparison(['NUTS'], ['Recovery', 'Location and scale'])
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    plotting.recovery_from_scores(axes[0, 0], ground_truth, ground_truth)
    plotting.location_scale_from_scores(axes[0, 1], ground_truth, np.exp(ground_truth))
    assert [ax.get_ylabel() for ax in axes[0]] == ['Estimate', 'Sigma Ratio']


def test_pair_grid_gives_each_present_parameter_one_row_and_one_column() -> None:
    """An absent parameter would leave an empty row and column in a grid of all parameters."""
    draws = np.random.default_rng(2).normal(size=(20, 4))  # (s, p)
    draws[:, 1] = np.nan
    figure, axes = plotting.pair_grid(draws)
    assert axes.shape == (3, 3)
    assert figure.axes == list(axes.flat)


def test_pair_grid_shares_the_x_axis_of_a_column_and_the_y_axis_of_a_row() -> None:
    """Each column shows one parameter on its x-axis, and each row shows one on its y-axis."""
    _, axes = plotting.pair_grid(np.zeros((20, 2)))
    axes[0, 1].set_xlim(0, 3)
    axes[0, 1].set_ylim(0, 5)
    assert axes[1, 1].get_xlim() == (0, 3)
    assert axes[0, 0].get_ylim() == (0, 5)
    assert axes[0, 0].get_xlim() != (0, 3)
    assert axes[1, 1].get_ylim() != (0, 5)


def test_pair_grid_aligns_the_names_of_the_rows() -> None:
    """Each name would otherwise stand as far left as the tick labels of its row are wide."""
    draws = np.random.default_rng(3).normal(size=(20, 2)) * [1, 1000]  # (s, p)
    figure, axes = plotting.pair_grid(draws)
    plotting.posterior_pairs(axes, draws)
    figure.draw_without_rendering()
    edges = [ax.yaxis.label.get_window_extent().x1 for ax in axes[:, 0]]
    assert edges[0] == pytest.approx(edges[1])


def test_pair_grid_has_the_cells_of_comparison() -> None:
    """Both grids of one paper print their cells and fonts at the same size."""
    figure, axes = plotting.pair_grid(np.zeros((20, 2)))
    expected_figure, expected_axes = plotting.comparison(METHODS, ['β', 'σ'])
    np.testing.assert_allclose(figure.get_size_inches(), expected_figure.get_size_inches())
    assert figure.dpi == expected_figure.dpi
    cell = _measure_cell(figure, axes[0, 0])
    assert cell[0] == pytest.approx(cell[1])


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


def _build_long_labels_grid() -> tuple[Figure, np.ndarray]:
    """A grid of two columns, filled with long labels."""
    figure, axes = plotting.comparison(['NUTS'], ['Coverage', 'Coverage'])
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    for ax in axes[0]:
        plotting.coverage_from_scores(ax, shares, LEVELS, names=['Prior', 'Posterior predictive'])
    return figure, axes


def _measure_cell(figure: Figure, ax: Axes) -> np.ndarray:
    """The cell's width and height in inches, once the figure is drawn."""
    figure.draw_without_rendering()
    return ax.get_window_extent().size / figure.dpi


@pytest.mark.parametrize(
    'position',
    [
        pytest.param('right', id='beside the grid'),
        pytest.param('below', id='below the grid'),
    ],
)
def test_legend_grows_the_figure_so_that_the_cells_keep_their_size(position: str) -> None:
    """A legend of long labels is wider than a cell, and the cells of a grid of few columns would
    shrink until their tick labels collide. The layout's padding around the legend takes a few
    hundredths of an inch from them.
    """
    figure, axes = _build_long_labels_grid()
    plotting.legend(figure, position=position)
    expected_figure, expected_axes = _build_long_labels_grid()
    cell = _measure_cell(figure, axes[0, 0])
    expected = _measure_cell(expected_figure, expected_axes[0, 0])
    np.testing.assert_allclose(cell, expected, rtol=0.03)


def test_legend_lists_its_labels_in_one_row_clear_below_the_grid_by_default() -> None:
    """A row of labels under a grid of few columns takes less room than a column beside it.
    The legend would overlap the x labels of the lowest row, as matplotlib's default pad is a few
    points.
    """
    figure, axes = _build_long_labels_grid()
    plotting.legend(figure)
    figure.draw_without_rendering()
    box = figure.legends[0]
    labels = [text.get_window_extent() for text in box.get_texts()]
    assert labels[0].y0 == labels[1].y0
    renderer = figure.canvas.get_renderer()
    grid_bottom = min(ax.get_tightbbox(renderer).y0 for ax in axes[0])
    gap = (grid_bottom - box.get_window_extent().y1) / figure.dpi
    assert gap > 0.05


@pytest.mark.parametrize('columns', [1, 2, 3])
def test_legend_below_centers_on_the_cells(columns: int) -> None:
    """The method names and y labels left of the grid would pull a legend centered on the figure
    off the cells, which a 3-column grid centers on its middle column.
    """
    figure, axes = plotting.comparison(METHODS, ['Coverage'] * columns)
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    for ax in axes.ravel():
        plotting.coverage_from_scores(ax, shares, LEVELS, names=['α', 'β'])
    plotting.legend(figure)
    figure.draw_without_rendering()
    box = figure.legends[0].get_window_extent()
    cells = (axes[0, 0].get_window_extent().x0 + axes[0, -1].get_window_extent().x1) / 2
    np.testing.assert_allclose((box.x0 + box.x1) / 2, cells, atol=1)


def test_legend_below_a_narrow_grid_fits_inside_the_figure() -> None:
    """A row of long labels is wider than a grid of one column, and a figure saved without a tight
    bounding box would cut its ends off.
    """
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    names = ['Prior predictive', 'Posterior predictive']
    plotting.coverage_from_scores(axes[0, 0], shares, LEVELS, names=names)
    plotting.legend(figure)
    figure.draw_without_rendering()
    box = figure.legends[0].get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= figure.bbox.width


def test_legend_beside_a_short_grid_fits_inside_the_figure() -> None:
    """A column of one label per dataset is taller than a grid of one row, and a figure saved
    without a tight bounding box would cut its ends off.
    """
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    datasets = 20
    shares = np.tile(LEVELS[:, None], (1, datasets))  # (levels, b)
    names = [str(index) for index in range(datasets)]
    plotting.coverage_from_scores(axes[0, 0], shares, LEVELS, names=names)
    plotting.legend(figure, title='Dataset', position='right')
    figure.draw_without_rendering()
    box = figure.legends[0].get_window_extent()
    assert box.y0 >= 0
    assert box.y1 <= figure.bbox.height


def test_legend_makes_its_lines_opaque_and_leaves_the_plots_alone() -> None:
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


def _build_filled_grid(rc: dict[str, float] | None = None) -> Figure:
    """A grid of two methods with two filled cells each, a box of scores and the legend, built
    inside an rc context of the settings given.
    """
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    shares = np.tile(LEVELS[:, None], (1, 2))  # (levels, p)
    with plt.rc_context(rc):
        figure, axes = plotting.comparison(METHODS, ['Coverage', 'Recovery'])
        for row in axes:
            plotting.coverage_from_scores(row[0], shares, LEVELS, annotations={'ECE': 0.01})
            plotting.recovery_from_scores(row[1], ground_truth, ground_truth)
        plotting.legend(figure)
    return figure


def _read_font_sizes(figure: Figure) -> set[float]:
    """The sizes of every visible text, read once the figure is drawn."""
    figure.draw_without_rendering()
    texts = [text for text in figure.findobj(Text) if text.get_visible() and text.get_text()]
    return {text.get_fontsize() for text in texts}


def test_a_filled_grid_takes_a_papers_font_sizes_which_font_size_scales() -> None:
    """A grid of 4-inch cells shrinks to a paper's column, where matplotlib's 10 pt would print at a
    few points, so its titles and labels stand well above the ticks without any rc context.
    A caller who sizes a grid for another width scales its titles, method names, axis labels,
    ticks, boxes and legend in one line, also when the figure is drawn after the context closes,
    as when it is saved.
    """
    figure = _build_filled_grid()
    default = _read_font_sizes(figure)
    top, bottom = figure.axes[0], figure.axes[2]
    (method, box) = top.texts
    legend = figure.legends[0].get_texts()[0]
    tick = bottom.get_xticklabels()[0]
    sizes = [top.title, bottom.xaxis.label, top.yaxis.label, tick, box, legend, method]
    assert [text.get_fontsize() for text in sizes] == [19, 19, 19, 13, 12, 17, 22]
    small = _read_font_sizes(_build_filled_grid({'font.size': 5}))
    assert default == {2 * size for size in small}


def test_a_parts_rc_key_overrides_its_default_size_and_font_size_scales_the_rest() -> None:
    """A paper's figure sizes one part apart (e.g. the legend) through the key matplotlib names for
    it, also when the figure is drawn after the context closes, while the boxes, which have no key,
    scale from 12 pt at 10 pt to 18 pt at 15 pt.
    """
    figure = _build_filled_grid({'font.size': 15, 'legend.fontsize': 20, 'figure.labelsize': 21})
    figure.draw_without_rendering()
    (method, box) = figure.axes[0].texts
    legend = figure.legends[0].get_texts()[0]
    assert [text.get_fontsize() for text in [method, legend, box]] == [21, 20, 18]


def _fill_recovery(ax: Axes) -> None:
    ground_truth = np.random.default_rng(0).normal(size=(10, 2))  # (b, p)
    plotting.recovery_from_scores(ax, ground_truth, ground_truth)


def _fill_coverage(ax: Axes) -> None:
    plotting.coverage_from_scores(ax, np.tile(LEVELS[:, None], (1, 2)), LEVELS)


def _read_legend_handles(
    title: str, fill: Callable[[Axes], None], rc: dict[str, float] | None
) -> list[Artist]:
    """The handles of the legend of a grid of one cell, filled inside an rc context of the settings
    given.
    """
    with plt.rc_context(rc):
        figure, axes = plotting.comparison(['NUTS'], [title])
        fill(axes[0, 0])
        plotting.legend(figure)
    return figure.legends[0].legend_handles


@pytest.mark.parametrize(
    'rc, diameter',
    [
        pytest.param(None, 11.9, id='the legend at its 17 pt'),
        pytest.param({'legend.fontsize': 30}, 21, id='the legend at 30 pt'),
    ],
)
def test_legend_dots_grow_with_the_legends_text(
    rc: dict[str, float] | None, diameter: float
) -> None:
    """A dot's diameter is 0.7 times the legend's font size, as in MetaBeta's comparison figure,
    so that a dot stays easy to match beside large text.
    """
    dots = _read_legend_handles('Recovery', _fill_recovery, rc)
    diameters = np.sqrt([dot.get_sizes()[0] for dot in dots])  # the sizes are areas
    np.testing.assert_allclose(diameters, diameter)


def _fill_band(ax: Axes) -> None:
    """Two parameters inside one labeled band."""
    rng = np.random.default_rng(2)
    ground_truth = rng.normal(size=(10, 2))  # (b, p)
    draws = rng.normal(size=(10, 20, 2))  # (b, s, p)
    plotting.posterior_pit(ax, draws, ground_truth, rng, band_labels=['Fixed', 'Fixed'])


def _fill_violins(ax: Axes) -> None:
    """A binary outcome over the violins of its replications."""
    rng = np.random.default_rng(3)
    plotting.predictive_density(ax, rng.integers(0, 2, (20, 30)), rng.integers(0, 2, 30))


@pytest.mark.parametrize(
    'fill, alpha',
    [
        pytest.param(_fill_band, look.SHADE['alpha'], id='a band'),
        pytest.param(_fill_violins, 0.4, id='violins'),
    ],
)
def test_legend_patches_keep_the_alpha_of_their_fill(
    fill: Callable[[Axes], None], alpha: float
) -> None:
    """An opaque patch would look far darker than the translucent fill it names."""
    handles = _read_legend_handles('Fill', fill, None)
    # a patch holds its alpha in its color
    colors = [handle.get_facecolor() for handle in handles if isinstance(handle, Patch)]
    assert [color[3] for color in colors] == [alpha]


def test_legend_takes_a_title_at_its_own_font_size() -> None:
    """A title names what the labels count (e.g. datasets), so the labels shrink to 0, 1, ..."""
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    plotting.coverage_from_scores(axes[0, 0], np.tile(LEVELS[:, None], (1, 2)), LEVELS)
    plotting.legend(figure, title='Dataset')
    title = figure.legends[0].get_title()
    assert title.get_text() == 'Dataset'
    assert title.get_fontsize() == 17


@pytest.mark.parametrize(
    'rc, width',
    [
        pytest.param(None, 3.4, id='the legend at its 17 pt'),
        pytest.param({'legend.fontsize': 30}, 6, id='the legend at 30 pt'),
    ],
)
def test_legend_lines_grow_with_the_legends_text(rc: dict[str, float] | None, width: float) -> None:
    """A line's width is 0.2 times the legend's font size, so that a line stays as easy to match
    beside large text as a dot.
    """
    lines = _read_legend_handles('Coverage', _fill_coverage, rc)
    np.testing.assert_allclose([line.get_linewidth() for line in lines], width)
