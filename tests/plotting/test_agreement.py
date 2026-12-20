"""The seams of agreement's plots: what `location_scale` and `distance` draw on the Axes they are
given, read back from its point sets, lines and axes.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import same_color
from matplotlib.text import Text

from bayesvet import agreement, plotting

# =====================================================================================
# location and scale
# =====================================================================================


def test_location_scale_draws_each_parameters_sigma_ratio_against_its_bias(ax: Axes) -> None:
    """Parameter 1 lacks its sigma ratio in dataset 2, so its pair is left out."""
    rng = np.random.default_rng(6)
    bias = rng.normal(size=(3, 2))  # (b, p)
    sigma_ratio = np.exp(rng.normal(size=(3, 2)))  # (b, p)
    sigma_ratio[2, 1] = np.nan
    plotting.location_scale(ax, bias, sigma_ratio)
    first, second = ax.collections
    expected = np.column_stack([bias[:, 0], sigma_ratio[:, 0]])
    np.testing.assert_array_equal(first.get_offsets(), expected)
    expected = np.column_stack([bias[:2, 1], sigma_ratio[:2, 1]])
    np.testing.assert_array_equal(second.get_offsets(), expected)


def test_location_scale_draws_the_lines_where_a_candidate_in_agreement_sits(ax: Axes) -> None:
    """A vertical line at a bias of 0 and a horizontal one at a sigma ratio of 1, each
    across the whole axis, and no diagonal, which would read as recovery.
    """
    plotting.location_scale(ax, np.array([[0.5], [-0.2]]), np.array([[0.8], [1.5]]))
    lines = {(tuple(line.get_xdata()), tuple(line.get_ydata())) for line in ax.get_lines()}
    assert lines == {((0, 0), (0, 1)), ((0, 1), (1, 1))}


def _read_tick_labels(labels: list[Text]) -> list[str]:
    """The texts of the tick labels drawn, without the empty ones."""
    return [label.get_text() for label in labels if label.get_text()]


def test_location_scale_puts_the_sigma_ratio_on_a_log_scale_with_its_ticks_in_decimals(
    ax: Axes,
) -> None:
    """A sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it."""
    plotting.location_scale(ax, np.array([[0.0], [0.1]]), np.array([[0.05], [0.3]]))
    assert (ax.get_xscale(), ax.get_yscale()) == ('linear', 'log')
    ax.figure.draw_without_rendering()
    assert '0.05' in _read_tick_labels(ax.get_yticklabels())


def test_location_scale_names_its_scores_on_its_axes(ax: Axes) -> None:
    """A reader never mistakes it for recovery's scatter against the ground truth."""
    plotting.location_scale(ax, np.zeros((2, 1)), np.ones((2, 1)))
    assert ax.get_xlabel() == 'Bias'
    assert ax.get_ylabel() == 'Sigma Ratio'


# =====================================================================================
# distance
# =====================================================================================


def _read_steps(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) corners of each labeled step line, by its label."""
    steps = {}
    for line in ax.get_lines():
        assert line.get_drawstyle() == 'steps-post'
        steps[line.get_label()] = line.get_xydata()
    return steps


def test_distance_draws_the_ecdf_of_each_present_parameter(ax: Axes) -> None:
    """Parameter 1 lacks its distance in dataset 2, which its ECDF leaves out, and the absent
    parameter 2 draws no line.
    """
    distances = np.array([[0.3, 0.2, np.nan], [0.1, 0.5, np.nan], [0.2, np.nan, np.nan]])  # (b, p)
    plotting.distance(ax, distances)
    steps = _read_steps(ax)
    assert list(steps) == ['0', '1']
    expected = np.array([[0.1, 0], [0.1, 1 / 3], [0.2, 2 / 3], [0.3, 1]])
    np.testing.assert_allclose(steps['0'], expected)
    expected = np.array([[0.2, 0], [0.2, 0.5], [0.5, 1]])
    np.testing.assert_allclose(steps['1'], expected)


def test_distance_draws_the_null_pooled_over_the_present_parameters_in_grey(ax: Axes) -> None:
    """One line of the null stays apart from the parameters' colors, and parameter 2 is absent."""
    distances = np.array([[0.5, 0.6, np.nan], [0.7, 0.8, np.nan]])  # (b, p)
    null = np.array([[0.4, 0.1, np.nan], [0.2, 0.3, np.nan]])  # (b, p)
    plotting.distance(ax, distances, null)
    expected = np.array([[0.1, 0], [0.1, 0.25], [0.2, 0.5], [0.3, 0.75], [0.4, 1]])
    np.testing.assert_allclose(_read_steps(ax)['Null'], expected)
    (line,) = [line for line in ax.get_lines() if line.get_label() == 'Null']
    assert same_color(line.get_color(), 'grey')


def test_distance_puts_the_distances_on_a_log_scale_with_their_ticks_in_decimals(
    ax: Axes,
) -> None:
    """A candidate in agreement and one far off differ by orders of magnitude."""
    plotting.distance(ax, np.array([[0.03], [2.0]]))
    assert ax.get_xscale() == 'log'
    ax.figure.draw_without_rendering()
    assert '0.05' in _read_tick_labels(ax.get_xticklabels())


def test_distance_names_the_metric_given_on_its_x_axis(ax: Axes) -> None:
    """W1 reads in reference SDs and the PIT distance on the probability scale, which only the
    caller knows.
    """
    plotting.distance(ax, np.array([[0.1], [0.2]]), metric='W1 Distance')
    assert ax.get_xlabel() == 'W1 Distance'
    assert ax.get_ylabel() == 'ECDF over Datasets'


# =====================================================================================
# marginal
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
        for left, right in zip(corners[:-1], corners[1:]):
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
    candidate = rng.normal(0.3, 0.7, size=40)  # (s,)
    reference = rng.normal(1.0, 2.0, size=30)  # (s',)
    plotting.marginal(ax, candidate, reference, weights)
    batched = None if weights is None else weights[None]
    w1 = agreement.w1_distance(candidate[None, :, None], reference[None, :, None], batched)
    np.testing.assert_allclose(_measure_shaded_area(ax), w1[0, 0])


def test_marginal_draws_both_ecdfs_in_reference_sds_from_the_reference_mean(ax: Axes) -> None:
    """The reference's draws 2, 4 and 6 have mean 4 and SD 2, so they read -1, 0 and 1, and the
    candidate's draws 3 and 8 read -0.5 and 2, stepping up by their weights 3/4 and 1/4.
    """
    candidate = np.array([3.0, 8.0])  # (s,)
    reference = np.array([2.0, 4.0, 6.0])  # (s',)
    plotting.marginal(ax, candidate, reference, np.array([3.0, 1.0]))
    steps = _read_steps(ax)
    expected = np.array([[-0.5, 0], [-0.5, 0.75], [2, 1]])
    np.testing.assert_allclose(steps['Candidate'], expected)
    expected = np.array([[-1, 0], [-1, 1 / 3], [0, 2 / 3], [1, 1]])
    np.testing.assert_allclose(steps['Reference'], expected)


def test_marginal_draws_the_candidate_in_dark_green_and_the_reference_dashed_in_gold(
    ax: Axes,
) -> None:
    """MetaBeta's colors of the marginals, and a dashed reference keeps the line of a candidate
    in agreement visible below it.
    """
    plotting.marginal(ax, np.array([0.0, 1.0]), np.array([0.5, 1.5]))
    candidate, reference = ax.get_lines()
    assert same_color(candidate.get_color(), 'darkgreen')
    assert same_color(reference.get_color(), 'darkgoldenrod')
    assert reference.get_linestyle() == '--'


def test_marginal_names_the_draws_on_its_axes(ax: Axes) -> None:
    """A reader never mistakes the ECDF over one dataset's draws for one over the datasets."""
    plotting.marginal(ax, np.array([0.0, 1.0]), np.array([0.5, 1.5]))
    assert ax.get_xlabel() == 'Draw'
    assert ax.get_ylabel() == 'ECDF over Draws'
