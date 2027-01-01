"""The look's seams: every public plot labels its parameters or datasets by the names given, each in
the color of its index, writes only the scores given, and sets its look on its own Axes, never
through matplotlib's global rcParams, so a caller's other figures keep theirs.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

from bayesvet import correctness, plotting
from bayesvet.plotting import look

LEVELS = np.array([0.5, 0.9])  # (levels,)

# =====================================================================================
# the variants from scores
# =====================================================================================
# each plots four parameters or datasets, the first of them absent


def _plot_posterior_pit(ax: Axes, **options) -> None:
    ranks = np.random.default_rng(0).random((20, 4))  # (b, p)
    ranks[:, 0] = np.nan
    bands = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(1))
    plotting.posterior_pit_from_scores(ax, bands, **options)


def _plot_coverage(ax: Axes, **options) -> None:
    """Calibrated coverage."""
    shares = np.tile(LEVELS[:, None], (1, 4))  # (levels, p)
    shares[:, 0] = np.nan
    plotting.coverage_from_scores(ax, shares, LEVELS, **options)


def _plot_recovery(ax: Axes, **options) -> None:
    """Perfect estimates."""
    ground_truth = np.random.default_rng(2).normal(size=(10, 4))  # (b, p)
    ground_truth[:, 0] = np.nan
    plotting.recovery_from_scores(ax, ground_truth, ground_truth, **options)


def _plot_location_scale(ax: Axes, **options) -> None:
    """A candidate in agreement with its reference."""
    rng = np.random.default_rng(3)
    bias = rng.normal(scale=0.1, size=(10, 4))  # (b, p)
    sigma_ratio = np.exp(rng.normal(scale=0.1, size=(10, 4)))  # (b, p)
    bias[:, 0] = np.nan
    sigma_ratio[:, 0] = np.nan
    plotting.location_scale_from_scores(ax, bias, sigma_ratio, **options)


def _plot_distance(ax: Axes, **options) -> None:
    """Without a null, whose line takes its own label, not a name."""
    distances = np.random.default_rng(5).uniform(0.02, 0.1, size=(10, 4))  # (b, p)
    distances[:, 0] = np.nan
    plotting.distance_from_scores(ax, distances, **options)


def _plot_marginal(ax: Axes, **options) -> None:
    """One parameter of a candidate in agreement with its reference, which takes no names and
    places its own box.
    """
    rng = np.random.default_rng(6)
    plotting.marginal([ax], rng.normal(size=(50, 1)), rng.normal(size=(50, 1)), **options)


def _plot_posterior_density(ax: Axes, **options) -> None:
    """One parameter's posterior over its prior, with its ground truth and its box."""
    rng = np.random.default_rng(7)
    draws = rng.normal(1.0, 0.5, size=(50, 1))  # (s, p)
    prior = rng.normal(size=(50, 1))  # (s, p)
    plotting.posterior_density([ax], draws, prior, np.array([1.2]), **options)


def _plot_posterior_pairs(ax: Axes) -> None:
    """A grid of its own, which leaves the Axes given empty."""
    rng = np.random.default_rng(7)
    draws = rng.normal(size=(50, 2))  # (s, p)
    prior = rng.normal(0.0, 2.0, size=(50, 2))  # (s, p)
    _, axes = plotting.pair_grid(draws)
    plotting.posterior_pairs(axes, draws, prior, np.array([1.2, 0.0]))


def _plot_predictive_density(ax: Axes) -> None:
    """One dataset's outcomes over its replications and the prior's."""
    rng = np.random.default_rng(8)
    replications = rng.normal(size=(20, 30))  # (s, n)
    prior_replications = rng.normal(0.0, 2.0, size=(20, 30))  # (s, n)
    plotting.predictive_density(
        ax, replications, rng.normal(size=30), prior_replications=prior_replications
    )


def _plot_predictive_pit(ax: Axes, **options) -> None:
    pit = np.random.default_rng(4).random((4, 30))  # (b, n)
    pit[0] = np.nan
    plotting.predictive_pit_from_scores(ax, pit, **options)


def _plot_predictive_check(ax: Axes, **options) -> None:
    """One statistic of three datasets, which takes no names."""
    observed = np.array([1.0, 2.0, 3.0])  # (b,)
    plotting.predictive_check_from_scores(ax, observed, observed - 1, observed + 1, **options)


NAMED = [
    pytest.param(_plot_posterior_pit, id='posterior_pit_from_scores'),
    pytest.param(_plot_coverage, id='coverage_from_scores'),
    pytest.param(_plot_recovery, id='recovery_from_scores'),
    pytest.param(_plot_location_scale, id='location_scale_from_scores'),
    pytest.param(_plot_distance, id='distance_from_scores'),
    pytest.param(_plot_predictive_pit, id='predictive_pit_from_scores'),
]

FROM_SCORES = NAMED + [
    pytest.param(_plot_predictive_check, id='predictive_check_from_scores'),
]


def _read_legend(ax: Axes) -> list[tuple[str, str]]:
    """Each label with the color of its line or points, without their alpha."""
    handles, labels = ax.get_legend_handles_labels()
    legend = []
    for handle, label in zip(handles, labels):
        if isinstance(handle, Line2D):
            color = handle.get_color()
        else:
            color = handle.get_facecolor()[0]
        legend += [(label, to_hex(color))]
    return legend


TAB10 = [to_hex(color) for color in matplotlib.colormaps['tab10'].colors[:4]]

GIVEN = ['#000000', '#aa0000', '#00aa00', '#0000aa']

# the colors a call passes and those of the four columns
COLORS = [
    pytest.param({}, TAB10, id='the palette, so a parameter keeps one color in every cell'),
    pytest.param(
        {'colors': GIVEN}, GIVEN, id='the colors given, e.g. one hue for related parameters'
    ),
]


@pytest.mark.parametrize(('options', 'colors'), COLORS)
@pytest.mark.parametrize('plot', NAMED)
def test_the_names_label_the_present_parameters_or_datasets_each_in_the_color_of_its_index(
    ax: Axes, plot, options: dict[str, list[str]], colors: list[str]
) -> None:
    """The color follows a parameter's index, not the order of plotting, so a parameter keeps its
    color also where an earlier one is absent.
    """
    plot(ax, names=['α', 'β₁', 'β₂', 'σ'], **options)
    assert _read_legend(ax) == list(zip(['β₁', 'β₂', 'σ'], colors[1:]))


@pytest.mark.parametrize('plot', FROM_SCORES)
def test_only_the_annotations_given_are_written_with_their_values(
    create_axes: Callable[[int], list[Axes]], plot
) -> None:
    """No plot annotates by default, so every number written is one the caller passed."""
    bare, annotated = create_axes(2)
    plot(bare)
    plot(annotated, annotations={'coverage error': -0.0123, 'absolute coverage error': 0.0456})
    text = '\n'.join(written.get_text() for written in annotated.texts)
    assert not bare.texts
    assert 'coverage error = -0.012' in text
    assert 'absolute coverage error = 0.046' in text


# =====================================================================================
# the plots that score the draws
# =====================================================================================
# each scores the draws of two parameters in ten datasets, or their replications, for its box


def _build_draws() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ground truth, a posterior around it and a reference."""
    rng = np.random.default_rng(9)
    ground_truth = rng.normal(size=(10, 2))  # (b, p)
    draws = ground_truth[:, None] + rng.normal(size=(10, 40, 2))  # (b, s, p)
    reference = ground_truth[:, None] + rng.normal(size=(10, 50, 2))  # (b, s', p)
    return ground_truth, draws, reference


def _score_recovery(ax: Axes, **options) -> None:
    ground_truth, draws, _ = _build_draws()
    plotting.recovery(ax, draws, ground_truth, **options)


def _score_posterior_pit(ax: Axes, **options) -> None:
    ground_truth, draws, _ = _build_draws()
    plotting.posterior_pit(ax, draws, ground_truth, np.random.default_rng(12), **options)


def _score_posterior_coverage(ax: Axes, **options) -> None:
    ground_truth, draws, _ = _build_draws()
    plotting.posterior_coverage(ax, draws, ground_truth, **options)


def _score_location_scale(ax: Axes, **options) -> None:
    _, draws, reference = _build_draws()
    plotting.location_scale(ax, draws, reference, **options)


def _score_w1_distance(ax: Axes, **options) -> None:
    _, draws, reference = _build_draws()
    plotting.w1_distance(ax, draws, reference, np.random.default_rng(10), **options)


def _score_predictive_coverage(ax: Axes, **options) -> None:
    """The draws stand in for replications of two outcomes."""
    ground_truth, draws, _ = _build_draws()
    plotting.predictive_coverage(ax, draws, ground_truth, np.random.default_rng(11), **options)


def _score_predictive_check(ax: Axes, **options) -> None:
    """The SD of each replication of the two outcomes."""
    ground_truth, draws, _ = _build_draws()
    replicated = draws.std(axis=2)  # (b, s)
    plotting.predictive_check(ax, replicated, ground_truth.std(axis=1), **options)


BOXED = [
    pytest.param(_score_recovery, id='recovery'),
    pytest.param(_score_posterior_pit, id='posterior_pit'),
    pytest.param(_score_posterior_coverage, id='posterior_coverage'),
    pytest.param(_plot_posterior_density, id='posterior_density'),
    pytest.param(_score_location_scale, id='location_scale'),
    pytest.param(_score_w1_distance, id='w1_distance'),
    pytest.param(_plot_marginal, id='marginal'),
    pytest.param(_score_predictive_coverage, id='predictive_coverage'),
    pytest.param(_score_predictive_check, id='predictive_check'),
]


@pytest.mark.parametrize('plot', BOXED)
def test_each_plot_that_scores_the_draws_writes_its_box_unless_told_not_to(
    create_axes: Callable[[int], list[Axes]], plot
) -> None:
    """A caller who reads the scores elsewhere (e.g. in a table) wants a clean cell."""
    shown, hidden = create_axes(2)
    plot(shown)
    plot(hidden, show_scores=False)
    assert len(shown.texts) == 1
    assert not hidden.texts


def _read_quarter(ax: Axes) -> str:
    """The quarter of the Axes that holds the center of the box of scores, as matplotlib names
    its corners.
    """
    ax.figure.draw_without_rendering()
    (text,) = ax.texts
    extent = text.get_window_extent().transformed(ax.transAxes.inverted())
    vertical = 'upper' if extent.y0 + extent.y1 > 1 else 'lower'
    horizontal = 'right' if extent.x0 + extent.x1 > 1 else 'left'
    return f'{vertical} {horizontal}'


# the corner a call passes and the one the box takes
CORNERS = [
    pytest.param({}, 'upper left', id='by default'),
    pytest.param({'corner': 'lower right'}, 'lower right', id='as specified'),
]


@pytest.mark.parametrize(('options', 'corner'), CORNERS)
@pytest.mark.parametrize('plot', FROM_SCORES)
def test_the_box_sits_at_the_upper_left_unless_told_otherwise(
    ax: Axes, plot, options: dict[str, str], corner: str
) -> None:
    """No corner stays free in every cell, e.g. where a distance's steps run up both sides."""
    plot(ax, annotations={'error': 0.01}, **options)
    assert _read_quarter(ax) == corner


@pytest.mark.parametrize('corner', ['upper left', 'upper right', 'lower left', 'lower right'])
def test_the_box_sits_in_each_corner(ax: Axes, corner: str) -> None:
    """Every plot hands its corner to one table of the corners, so one plot checks them all."""
    _plot_coverage(ax, annotations={'error': 0.01}, corner=corner)
    assert _read_quarter(ax) == corner


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(_plot_posterior_pit, id='posterior_pit_from_scores'),
        pytest.param(_plot_predictive_pit, id='predictive_pit_from_scores'),
    ],
)
def test_a_pit_plot_ticks_the_fractional_ranks_every_fifth(ax: Axes, plot) -> None:
    """A small cell's automatic ticks fall to 0 and 1 alone at the default font sizes."""
    ax.figure.set_size_inches(3, 3)
    plot(ax)
    np.testing.assert_allclose(np.diff(ax.get_xticks()), 0.2)


def test_a_pit_plot_in_a_grid_ticks_its_y_axis_at_round_steps_as_densely_as_its_x_axis() -> None:
    """A difference from the uniform within about ±0.06, where the x-axis ticks every 0.2 of its
    width: the y-axis ticks every 0.02, not every 0.025, which writes a third decimal.
    """
    grid = (np.arange(400) + 0.5) / 400  # (n,)
    pit = np.stack([grid**0.85, grid ** (1 / 0.85)])  # (b, n)
    figure, axes = plotting.comparison(['NUTS'], ['Predictive PIT'])
    plotting.predictive_pit_from_scores(axes[0, 0], pit)
    figure.draw_without_rendering()
    np.testing.assert_allclose(np.diff(axes[0, 0].get_yticks()), 0.02)


def _measure_spacing(ax: Axes, axis: str) -> float:
    """The mean distance on screen between an axis's ticks in view, read once drawn."""
    ax.figure.draw_without_rendering()
    if axis == 'x':
        ticks, limits, column = ax.get_xticks(), ax.get_xlim(), 0
    else:
        ticks, limits, column = ax.get_yticks(), ax.get_ylim(), 1
    low, high = sorted(limits)
    shown = ticks[(ticks >= low) & (ticks <= high)]
    points = np.column_stack([shown, shown])
    return float(np.mean(np.diff(ax.transData.transform(points)[:, column])))


def _read_mantissa(ticks: np.ndarray) -> float:
    """The step between the ticks divided by its power of ten."""
    step = float(np.diff(ticks)[0])
    return round(step / 10 ** math.floor(math.log10(step)), 6)


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(_plot_posterior_pit, id='posterior_pit_from_scores'),
        pytest.param(_plot_coverage, id='coverage_from_scores'),
        pytest.param(_plot_posterior_density, id='posterior_density'),
        pytest.param(_plot_distance, id='distance_from_scores'),
        pytest.param(_plot_predictive_pit, id='predictive_pit_from_scores'),
        pytest.param(_plot_predictive_check, id='predictive_check_from_scores'),
        pytest.param(_plot_predictive_density, id='predictive_density'),
    ],
)
def test_a_linear_y_axis_ticks_at_a_round_step_spaced_about_as_its_x_axis(ax: Axes, plot) -> None:
    """The grid's cells are about square, so the nearest of the steps 1, 2 and 5 times a power of
    ten lies within a factor of √2.5 of the x-axis's spacing on screen. Recovery instead keeps its
    equal axes, the marginal keeps its steps of a fifth, and the location and scale plot keeps its
    log scale.
    """
    ax.figure.set_size_inches(4, 4)
    plot(ax)
    ratio = _measure_spacing(ax, 'y') / _measure_spacing(ax, 'x')
    assert _read_mantissa(ax.get_yticks()) in {1, 2, 5}
    assert 1 / math.sqrt(2.5) <= ratio <= math.sqrt(2.5)


def test_a_distance_plot_with_one_x_tick_in_view_still_ticks_the_middle_of_its_y_axis(
    ax: Axes,
) -> None:
    """Distances within one decade (here 0.1 and 0.2) leave one x tick in view. Its spacing to the
    ticks beyond the view exceeds the plot, and squares of that size would leave the y tick at 0.
    """
    plotting.distance_from_scores(ax, np.array([[0.1], [0.2]]))
    ax.figure.draw_without_rendering()
    np.testing.assert_allclose(ax.get_yticks(), [0, 0.5, 1])


def test_a_linear_x_axis_ticks_at_a_round_step(ax: Axes) -> None:
    """matplotlib's own ticks also step by 1.5 or 2.5 times a power of ten, here every 1.5."""
    ground_truth = np.linspace(-3.2, 3.2, 20)[:, None]  # (b, p)
    ax.figure.set_size_inches(4, 4)
    plotting.recovery_from_scores(ax, ground_truth, ground_truth)
    assert _read_mantissa(ax.get_xticks()) in {1, 2, 5}


def test_style_axes_keeps_the_ticks_a_plot_chose(ax: Axes) -> None:
    ax.plot([0, 1], [0, 1])
    ax.xaxis.set_major_locator(FixedLocator([0.3]))
    ax.yaxis.set_major_locator(FixedLocator([0.7]))
    look.style_axes(ax, 'x', 'y')
    assert (list(ax.get_xticks()), list(ax.get_yticks())) == ([0.3], [0.7])


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(_plot_recovery, id='recovery_from_scores'),
        pytest.param(_plot_location_scale, id='location_scale_from_scores'),
    ],
)
def test_the_points_cover_the_dashed_guides(ax: Axes, plot) -> None:
    """matplotlib gives points the guides' zorder, so the guides, plotted last, would cover them."""
    plot(ax)
    highest_guide = max(line.get_zorder() for line in ax.get_lines())
    assert all(points.get_zorder() > highest_guide for points in ax.collections)


def test_a_grid_shows_a_columns_repeated_x_label_on_its_lowest_cell_whatever_the_order() -> None:
    """A caller's own grid repeats a label too, also where its rows share no x-axis, and fills its
    cells in any order, here bottom to top.
    """
    _, axes = plt.subplots(2, 1)
    for ax in reversed(axes):
        _plot_recovery(ax)
    assert [ax.get_xlabel() for ax in axes] == ['', 'Ground Truth']


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(_plot_distance, id='distance_from_scores'),
        pytest.param(_plot_marginal, id='marginal'),
    ],
)
def test_an_ecdf_leaves_a_margin_beyond_0_and_1(ax: Axes, plot) -> None:
    """matplotlib's ecdf pins the y-axis to [0, 1], unlike the axes of every other cell."""
    plot(ax)
    bottom, top = ax.get_ylim()
    assert bottom < 0
    assert top > 1


# =====================================================================================
# global settings
# =====================================================================================


def _plot_comparison(ax: Axes) -> None:
    """A grid of its own, which leaves the Axes given empty."""
    plotting.comparison(['NUTS', 'ADVI'], ['Coverage'])


def _plot_legend(ax: Axes) -> None:
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    _plot_coverage(axes[0, 0])
    plotting.legend(figure)


BOX = {'annotations': {'error': 0.01}}

# every public plot, each from scores with its box, and the layout
EVERY_PLOT = [
    pytest.param(_plot_posterior_pit, BOX, id='posterior_pit_from_scores'),
    pytest.param(_plot_coverage, BOX, id='coverage_from_scores'),
    pytest.param(_plot_recovery, BOX, id='recovery_from_scores'),
    pytest.param(_plot_location_scale, BOX, id='location_scale_from_scores'),
    pytest.param(_plot_distance, BOX, id='distance_from_scores'),
    pytest.param(_plot_predictive_pit, BOX, id='predictive_pit_from_scores'),
    pytest.param(_plot_predictive_check, BOX, id='predictive_check_from_scores'),
    pytest.param(_plot_marginal, {}, id='marginal'),
    pytest.param(_plot_posterior_density, {}, id='posterior_density'),
    pytest.param(_plot_posterior_pairs, {}, id='posterior_pairs and pair_grid'),
    pytest.param(_plot_predictive_density, {}, id='predictive_density'),
    pytest.param(_plot_comparison, {}, id='comparison'),
    pytest.param(_plot_legend, {}, id='legend'),
]


@pytest.mark.parametrize(('plot', 'options'), EVERY_PLOT)
def test_every_plot_and_the_layout_leave_the_rcparams_unchanged(
    ax: Axes, plot, options: dict[str, dict[str, float]]
) -> None:
    before = dict(matplotlib.rcParams)
    plot(ax, **options)
    assert dict(matplotlib.rcParams) == before
