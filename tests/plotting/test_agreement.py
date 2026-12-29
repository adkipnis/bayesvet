"""The seams of agreement's plots: what each `_from_scores` variant and `marginal` plot on the Axes
they are given, read back from its point sets, lines and axes.
Each plot visualizes the panel's scores of the draws through its `_from_scores` variant, weighted
or not, and an absent value as if it were left out.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import same_color, to_rgba
from matplotlib.text import Text

from bayesvet import agreement, nulls, plotting


def _read_steps(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) corners of each labeled step line, by its label."""
    steps = {}
    for line in ax.get_lines():
        assert line.get_drawstyle() == 'steps-post'
        steps[line.get_label()] = line.get_xydata()
    return steps


def _read_tick_labels(labels: list[Text]) -> list[str]:
    """The texts of the rendered tick labels, without the empty ones."""
    return [label.get_text() for label in labels if label.get_text()]


def _build_samples() -> tuple[np.ndarray, np.ndarray]:
    """A candidate's 40 draws and a reference's 50 of three parameters in 30 datasets, the
    candidate shifted and narrowed.
    """
    rng = np.random.default_rng(20)
    candidate = rng.normal(0.3, 0.8, size=(30, 40, 3))  # (b, s, p)
    reference = rng.normal(size=(30, 50, 3))  # (b, s', p)
    return candidate, reference


WEIGHTS = [
    pytest.param(None, id='unweighted'),
    pytest.param(np.random.default_rng(21).exponential(size=(30, 40)), id='weighted'),
]


NAMES = ['α', 'β', 'σ']

COLORS = ['black', 'firebrick', 'goldenrod']


# =====================================================================================
# bias and sigma ratio
# =====================================================================================


def test_location_scale_from_scores_plots_each_parameters_sigma_ratio_against_its_bias(
    ax: Axes,
) -> None:
    """Parameter 1 lacks its sigma ratio in dataset 2, so its pair is left out."""
    rng = np.random.default_rng(6)
    bias = rng.normal(size=(3, 2))  # (b, p)
    sigma_ratio = np.exp(rng.normal(size=(3, 2)))  # (b, p)
    sigma_ratio[2, 1] = np.nan
    plotting.location_scale_from_scores(ax, bias, sigma_ratio)
    first, second = ax.collections
    expected = np.column_stack([bias[:, 0], sigma_ratio[:, 0]])
    np.testing.assert_array_equal(first.get_offsets(), expected)
    expected = np.column_stack([bias[:2, 1], sigma_ratio[:2, 1]])
    np.testing.assert_array_equal(second.get_offsets(), expected)


def test_location_scale_from_scores_plots_the_lines_where_a_candidate_in_agreement_sits(
    ax: Axes,
) -> None:
    """A vertical line at a bias of 0 and a horizontal one at a sigma ratio of 1, each
    across the whole axis, and no diagonal, which would read as recovery.
    """
    plotting.location_scale_from_scores(ax, np.array([[0.5], [-0.2]]), np.array([[0.8], [1.5]]))
    lines = {(tuple(line.get_xdata()), tuple(line.get_ydata())) for line in ax.get_lines()}
    assert lines == {((0, 0), (0, 1)), ((0, 1), (1, 1))}


def test_location_scale_from_scores_puts_the_sigma_ratio_on_a_log_scale_with_its_ticks_in_decimals(
    ax: Axes,
) -> None:
    """A sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it."""
    plotting.location_scale_from_scores(ax, np.array([[0.0], [0.1]]), np.array([[0.05], [0.3]]))
    assert (ax.get_xscale(), ax.get_yscale()) == ('linear', 'log')
    ax.figure.draw_without_rendering()
    assert '0.05' in _read_tick_labels(ax.get_yticklabels())


def test_location_scale_from_scores_names_its_scores_on_its_axes(ax: Axes) -> None:
    """A reader never mistakes it for recovery's scatter against the ground truth."""
    plotting.location_scale_from_scores(ax, np.zeros((2, 1)), np.ones((2, 1)))
    assert ax.get_xlabel() == 'Bias'
    assert ax.get_ylabel() == 'Sigma Ratio'


@pytest.mark.parametrize('weights', WEIGHTS)
def test_location_scale_plots_its_scores_through_location_scale_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    candidate, reference = _build_samples()
    plotting.location_scale(ax, candidate, reference, weights, NAMES, COLORS)
    bias = agreement.bias(candidate, reference, weights)  # (b, p)
    sigma_ratio = agreement.sigma_ratio(candidate, reference, weights)  # (b, p)
    annotations = {
        'bias': float(np.mean(np.median(bias, axis=0))),
        'sigma ratio': float(np.mean(np.median(sigma_ratio, axis=0))),
    }
    plotting.location_scale_from_scores(expected_ax, bias, sigma_ratio, NAMES, COLORS, annotations)
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# distances
# =====================================================================================


def test_distance_from_scores_plots_the_ecdf_of_each_present_parameter(ax: Axes) -> None:
    """Parameter 1 lacks its distance in dataset 2, which its ECDF leaves out, and the absent
    parameter 2 has no line.
    """
    distances = np.array([[0.3, 0.2, np.nan], [0.1, 0.5, np.nan], [0.2, np.nan, np.nan]])  # (b, p)
    plotting.distance_from_scores(ax, distances)
    steps = _read_steps(ax)
    assert list(steps) == ['0', '1']
    expected = np.array([[0.1, 0], [0.1, 1 / 3], [0.2, 2 / 3], [0.3, 1]])
    np.testing.assert_allclose(steps['0'], expected)
    expected = np.array([[0.2, 0], [0.2, 0.5], [0.5, 1]])
    np.testing.assert_allclose(steps['1'], expected)


def test_distance_from_scores_plots_the_null_pooled_over_the_present_parameters_in_black(
    ax: Axes,
) -> None:
    """One line of the null stays apart from the parameters' colors and the gray guides, and its
    dashes keep the lines of a candidate in agreement visible below it. Parameter 2 is absent.
    """
    distances = np.array([[0.5, 0.6, np.nan], [0.7, 0.8, np.nan]])  # (b, p)
    null = np.array([[0.4, 0.1, np.nan], [0.2, 0.3, np.nan]])  # (b, p)
    plotting.distance_from_scores(ax, distances, null)
    expected = np.array([[0.1, 0], [0.1, 0.25], [0.2, 0.5], [0.3, 0.75], [0.4, 1]])
    np.testing.assert_allclose(_read_steps(ax)['Null'], expected)
    (line,) = [line for line in ax.get_lines() if line.get_label() == 'Null']
    assert same_color(line.get_color(), 'black')
    assert line.get_linestyle() == '--'


def test_distance_from_scores_puts_the_distances_on_a_log_scale_with_their_ticks_in_decimals(
    ax: Axes,
) -> None:
    """A candidate in agreement and one far off differ by orders of magnitude."""
    plotting.distance_from_scores(ax, np.array([[0.03], [2.0]]))
    assert ax.get_xscale() == 'log'
    ax.figure.draw_without_rendering()
    assert '0.3' in _read_tick_labels(ax.get_xticklabels())


def _read_label_extents(ax: Axes) -> list[tuple[float, float]]:
    """The left and right edge of each visible x tick label in pixels, read once the figure is
    drawn.
    """
    ax.figure.draw_without_rendering()
    extents = []
    for label in ax.get_xticklabels():
        if label.get_visible() and label.get_text():
            box = label.get_window_extent()
            extents += [(box.x0, box.x1)]
    return extents


def test_distance_from_scores_leaves_room_between_its_tick_labels() -> None:
    """Distances spanning two decades in a grid's 4-inch cell, whose labels at 1, 2 and 5 times a
    power of ten ran into each other at the default font sizes.
    """
    _, axes = plotting.comparison(['NUTS'], ['Distance'])
    distances = np.geomspace(0.02, 2, 30)[:, None]  # (b, p)
    plotting.distance_from_scores(axes[0, 0], distances)
    extents = _read_label_extents(axes[0, 0])
    gaps = [right[0] - left[1] for left, right in pairwise(extents)]
    assert min(gaps) > 0


def test_distance_from_scores_names_the_metric_given_on_its_x_axis(ax: Axes) -> None:
    """W1 reads in reference SDs and the PIT distance on the probability scale, which only the
    caller knows.
    """
    plotting.distance_from_scores(ax, np.array([[0.1], [0.2]]), metric='W1 Distance')
    assert ax.get_xlabel() == 'W1 Distance'
    assert ax.get_ylabel() == 'ECDF'


def test_w1_distance_plots_an_unweighted_candidate_beside_its_permutation_null(
    ax: Axes, expected_ax: Axes, assert_same_plot: Callable[[Axes, Axes], None]
) -> None:
    """The null is one permutation's scores, one per dataset and parameter like the distances,
    and the box sits in the lower right.
    """
    candidate, reference = _build_samples()
    plotting.w1_distance(
        ax, candidate, reference, np.random.default_rng(22), names=NAMES, colors=COLORS
    )
    rng = np.random.default_rng(22)
    w1 = nulls.permutation_null(agreement.w1_distance, candidate, reference, rng)
    annotations = {
        'W1 dist.': float(np.mean(np.median(w1.statistic, axis=0))),
        'p-value': float(np.mean(w1.p_value)),
    }
    plotting.distance_from_scores(
        expected_ax,
        w1.statistic,
        w1.null[0],
        NAMES,
        COLORS,
        annotations,
        corner='lower right',
    )
    assert_same_plot(ax, expected_ax)


def test_w1_distance_plots_a_weighted_candidate_beside_the_random_split_null(
    ax: Axes, expected_ax: Axes, assert_same_plot: Callable[[Axes, Axes], None]
) -> None:
    """A weighted candidate's draws are not exchangeable with the reference's, so the floor comes
    from the reference alone and has no p-value.
    """
    candidate, reference = _build_samples()
    weights = np.random.default_rng(21).exponential(size=(30, 40))  # (b, s)
    plotting.w1_distance(
        ax, candidate, reference, np.random.default_rng(22), weights, NAMES, COLORS
    )
    w1 = agreement.w1_distance(candidate, reference, weights)  # (b, p)
    rng = np.random.default_rng(22)
    null = nulls.random_split_null(agreement.w1_distance, reference, rng)  # (b, p)
    annotations = {'W1 dist.': float(np.mean(np.median(w1, axis=0)))}
    plotting.distance_from_scores(
        expected_ax,
        w1,
        null,
        NAMES,
        COLORS,
        annotations,
        corner='lower right',
    )
    assert_same_plot(ax, expected_ax)


@pytest.mark.parametrize(
    ('options', 'label'),
    [
        pytest.param({}, 'Distance', id='the box names W1'),
        pytest.param({'show_scores': False}, 'W1 Distance', id='no box'),
    ],
)
def test_w1_distance_names_its_metric_once(ax: Axes, options: dict[str, bool], label: str) -> None:
    """The metric is read off the box, or off the x-axis if the box is hidden."""
    candidate, reference = _build_samples()
    plotting.w1_distance(ax, candidate, reference, np.random.default_rng(22), **options)
    assert ax.get_xlabel() == label


# =====================================================================================
# marginals
# =====================================================================================


def _measure_shaded_area(ax: Axes) -> float:
    """The area of the shading, whose edges are horizontal or vertical, summed over the vertical
    strips between its corners, each covered between alternate horizontal edges.
    """
    (shading,) = ax.collections
    area = 0.0
    for path in shading.get_paths():
        starts = path.vertices[:-1]
        ends = path.vertices[1:]
        horizontal = starts[:, 1] == ends[:, 1]
        lefts = np.minimum(starts[:, 0], ends[:, 0])
        rights = np.maximum(starts[:, 0], ends[:, 0])
        corners = np.unique(path.vertices[:, 0])
        for left, right in pairwise(corners):
            middle = (left + right) / 2
            spanning = horizontal & (lefts < middle) & (rights > middle)
            heights = np.sort(starts[spanning, 1])
            area += (right - left) * np.sum(heights[1::2] - heights[::2])
    return area


@pytest.mark.parametrize(
    'weights',
    [
        pytest.param(None, id='unweighted'),
        pytest.param(np.random.default_rng(8).exponential(size=40), id='weighted'),
    ],
)
def test_marginal_shades_an_area_equal_to_w1(ax: Axes, weights: np.ndarray | None) -> None:
    """The x axis reads in reference SDs from the reference's mean, as W1 does, so the area
    between both ECDFs is the candidate's W1, also where they cross.
    """
    rng = np.random.default_rng(7)
    candidate = rng.normal(0.3, 0.7, size=(40, 1))  # (s, p)
    reference = rng.normal(1.0, 2.0, size=(30, 1))  # (s', p)
    plotting.marginal([ax], candidate, reference, weights)
    batched = None if weights is None else weights[None]
    w1 = agreement.w1_distance(candidate[None], reference[None], batched)
    np.testing.assert_allclose(_measure_shaded_area(ax), w1[0, 0])


def test_marginal_plots_both_ecdfs_in_reference_sds_from_the_reference_mean(ax: Axes) -> None:
    """The reference's draws 2, 4 and 6 have mean 4 and SD 2, so they read -1, 0 and 1, and the
    candidate's draws 3 and 8 read -0.5 and 2, stepping up by their weights 3/4 and 1/4.
    """
    candidate = np.array([[3.0], [8.0]])  # (s, p)
    reference = np.array([[2.0], [4.0], [6.0]])  # (s', p)
    plotting.marginal([ax], candidate, reference, np.array([3.0, 1.0]))
    steps = _read_steps(ax)
    expected = np.array([[-0.5, 0], [-0.5, 0.75], [2, 1]])
    np.testing.assert_allclose(steps['Candidate'], expected)
    expected = np.array([[-1, 0], [-1, 1 / 3], [0, 2 / 3], [1, 1]])
    np.testing.assert_allclose(steps['Reference'], expected)


def test_marginal_plots_the_candidate_in_dark_green_and_the_reference_dashed_in_gray(
    ax: Axes,
) -> None:
    """A dashed reference keeps the line of a candidate in agreement visible below it."""
    plotting.marginal([ax], np.array([[0.0], [1.0]]), np.array([[0.5], [1.5]]))
    candidate, reference = ax.get_lines()
    assert same_color(candidate.get_color(), 'darkgreen')
    assert same_color(reference.get_color(), '#9c9c9c')
    assert (candidate.get_linestyle(), reference.get_linestyle()) == ('-', '--')


def test_marginal_plots_the_candidate_in_the_color_that_the_caller_passes(ax: Axes) -> None:
    """A caller tells several methods apart by their color, but the reference stays the same."""
    candidate, reference = np.array([[0.0], [1.0]]), np.array([[0.5], [1.5]])  # (s, p), (s', p)
    plotting.marginal([ax], candidate, reference, color='firebrick')
    candidate_line, reference_line = ax.get_lines()
    assert same_color(candidate_line.get_color(), 'firebrick')
    assert same_color(reference_line.get_color(), '#9c9c9c')


@pytest.mark.parametrize(
    ('options', 'shade'),
    [
        pytest.param({}, '#4e804e', id='dark green'),
        pytest.param({'color': 'firebrick'}, '#a75f5f', id='the color of the caller'),
    ],
)
def test_marginal_shades_the_area_in_a_light_and_grayish_version_of_the_candidate_color(
    ax: Axes, options: dict[str, str], shade: str
) -> None:
    """Each shade is halfway between the candidate's color and the reference's gray."""
    plotting.marginal([ax], np.array([[0.0], [1.0]]), np.array([[0.5], [1.5]]), **options)
    (area,) = ax.collections
    np.testing.assert_allclose(area.get_facecolor()[0], to_rgba(shade, alpha=0.25))


def test_marginal_ticks_the_ecdf_in_steps_of_a_fifth(ax: Axes) -> None:
    """Also over a narrow x-axis, whose few ticks would thin out those of the ECDF."""
    plotting.marginal([ax], np.array([[0.0], [1.0]]), np.array([[0.5], [1.5]]))
    low, high = ax.get_ylim()
    ticks = ax.get_yticks()
    visible = ticks[(ticks >= low) & (ticks <= high)]
    np.testing.assert_allclose(visible, [0, 0.2, 0.4, 0.6, 0.8, 1], atol=1e-12)


def test_marginal_names_the_draws_on_its_axes(ax: Axes) -> None:
    """A reader never mistakes the ECDF over one dataset's draws for one over the datasets."""
    plotting.marginal([ax], np.array([[0.0], [1.0]]), np.array([[0.5], [1.5]]))
    assert ax.get_xlabel() == 'Standardized draw'
    assert ax.get_ylabel() == 'ECDF over draws'


@pytest.mark.parametrize('weights', WEIGHTS)
def test_marginal_writes_the_scores_that_a_batch_gives_its_dataset_and_parameter(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """A batch scores every dataset and parameter, and the marginal of parameter 1 in dataset 4
    writes the same scores in the lower right, which both rising ECDFs leave free.
    """
    candidate, reference = _build_samples()
    dataset_weights = None if weights is None else weights[4]  # (s,)
    plotting.marginal([ax], candidate[4][:, [1]], reference[4][:, [1]], dataset_weights)
    w1 = agreement.w1_distance(candidate, reference, weights)  # (b, p)
    pit_distance = agreement.pit_distance(candidate, reference, weights)  # (b, p)
    (box,) = ax.texts
    assert box.get_text() == f'W1 dist. = {w1[4, 1]:.3f}\nPIT dist. = {pit_distance[4, 1]:.3f}'
    x, y = box.get_position()
    assert x > 0.5
    assert y < 0.5


def test_marginal_plots_each_parameter_in_its_own_axes_as_a_one_cell_row_does(
    create_axes: Callable[[int], list[Axes]],
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """A caller fills one row of a grid in one call, one cell per parameter."""
    candidate, reference = _build_samples()
    axes = create_axes(3)
    plotting.marginal(axes, candidate[4], reference[4])
    for j, ax in enumerate(axes):
        expected = create_axes(1)
        plotting.marginal(expected, candidate[4][:, [j]], reference[4][:, [j]])
        assert_same_plot(ax, expected[0])


def test_marginal_leaves_the_axes_of_an_absent_parameter_empty(
    create_axes: Callable[[int], list[Axes]],
) -> None:
    """A padded dataset marks a parameter it lacks by NaN draws in both samples."""
    candidate, reference = _build_samples()
    candidate[4, :, 1] = np.nan
    reference[4, :, 1] = np.nan
    axes = create_axes(3)
    plotting.marginal(axes, candidate[4], reference[4])
    assert not axes[1].get_lines()
    assert not axes[1].texts
    assert [line.get_label() for line in axes[2].get_lines()] == ['Candidate', 'Reference']


# =====================================================================================
# every plot
# =====================================================================================


def _hold_some_datasets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One parameter absent from datasets 0 to 9 of a padded batch, with both samples NaN there,
    and the datasets it occurs in alone.
    """
    candidate, reference = _build_samples()
    candidate = candidate[..., :1]  # (b, s, 1)
    reference = reference[..., :1]  # (b, s', 1)
    padding = np.arange(30)[:, None, None] < 10  # (b, 1, 1)
    padded_candidate = np.where(padding, np.nan, candidate)  # (b, s, 1)
    padded_reference = np.where(padding, np.nan, reference)  # (b, s', 1)
    return padded_candidate, padded_reference, candidate[10:], reference[10:]


def _hold_no_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A fourth parameter absent from every dataset, and the three others alone."""
    candidate, reference = _build_samples()
    padded_candidate = np.concatenate([candidate, np.full((30, 40, 1), np.nan)], axis=2)
    padded_reference = np.concatenate([reference, np.full((30, 50, 1), np.nan)], axis=2)
    return padded_candidate, padded_reference, candidate, reference


def _plot_w1_distance(ax: Axes, candidate: np.ndarray, reference: np.ndarray) -> None:
    plotting.w1_distance(ax, candidate, reference, np.random.default_rng(23))


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(plotting.location_scale, id='location and scale'),
        pytest.param(_plot_w1_distance, id='W1 distance'),
    ],
)
@pytest.mark.parametrize(
    'build',
    [
        pytest.param(_hold_some_datasets, id='absent from some datasets'),
        pytest.param(_hold_no_dataset, id='absent from every dataset'),
    ],
)
def test_a_plot_visualizes_an_absent_parameter_as_if_it_were_left_out(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    plot: Callable[[Axes, np.ndarray, np.ndarray], None],
    build: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """A padded batch marks a parameter a dataset lacks by a reference that is NaN in every draw,
    and the medians over the datasets and their average over the parameters leave it out.
    """
    padded_candidate, padded_reference, candidate, reference = build()
    plot(ax, padded_candidate, padded_reference)
    plot(expected_ax, candidate, reference)
    assert_same_plot(ax, expected_ax)
