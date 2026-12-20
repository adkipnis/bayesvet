"""The seams of agreement's plots: what `location_scale` and `distance` draw on the Axes they are
given, read back from its point sets, lines and axes.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import same_color
from matplotlib.text import Text

from bayesvet import plotting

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
