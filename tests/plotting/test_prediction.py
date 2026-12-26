"""The seams of prediction's plots: what each `_from_scores` variant plots on the Axes it is given,
read back from its lines and point sets.
Each plot visualizes the panel's scores of the draws through its `_from_scores` variant, weighted
or not, and an absent value as if it were left out.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection

from bayesvet import correctness, plotting, prediction, summaries


def _build_replications() -> tuple[np.ndarray, np.ndarray]:
    """40 replications of 15 outcomes in 20 datasets, and the outcomes, drawn wider."""
    rng = np.random.default_rng(30)
    replications = rng.normal(size=(20, 40, 15))  # (b, s, n)
    outcomes = rng.normal(0.0, 1.5, size=(20, 15))  # (b, n)
    return replications, outcomes


WEIGHTS = [
    pytest.param(None, id='unweighted'),
    pytest.param(np.random.default_rng(31).exponential(size=(20, 40)), id='weighted'),
]


# =====================================================================================
# probability integral transform
# =====================================================================================


def _read_lines(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each labeled line, by its label; the diagonal has none."""
    lines = {}
    for line in ax.get_lines():
        label = line.get_label()
        if not label.startswith('_'):
            lines[label] = line.get_xydata()
    return lines


def _step(x: np.ndarray, jumps: list[float]) -> np.ndarray:
    """The ECDF of the values `jumps` at x, worked by hand: it rises by an equal share at each."""
    return np.sum(x[:, None] >= np.array(jumps), axis=1) / len(jumps)


DELTA = [
    pytest.param(True, id='the difference from the uniform'),
    pytest.param(False, id='the ECDF'),
]


@pytest.mark.parametrize('delta', DELTA)
def test_predictive_pit_from_scores_plots_the_ecdf_of_each_dataset(ax: Axes, delta: bool) -> None:
    pit = np.array([[0.25, 0.75, 0.5], [0.9, 0.1, 0.5]])  # (b, n)
    plotting.predictive_pit_from_scores(ax, pit, delta=delta)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1']
    for points, jumps in zip(lines.values(), [[0.25, 0.5, 0.75], [0.1, 0.5, 0.9]]):
        x = points[:, 0]
        shift = x if delta else 0
        np.testing.assert_allclose(points[:, 1], _step(x, jumps) - shift)


def test_predictive_pit_from_scores_leaves_out_an_absent_outcome_and_a_dataset_without_outcomes(
    ax: Axes,
) -> None:
    """A padded batch marks an absent outcome by a NaN PIT, so dataset 0 still reaches 1 over its
    two outcomes and dataset 1, which holds none, has no line.
    """
    pit = np.array([[0.25, np.nan, 0.75], [np.nan, np.nan, np.nan]])  # (b, n)
    plotting.predictive_pit_from_scores(ax, pit, delta=False)
    lines = _read_lines(ax)
    assert list(lines) == ['0']
    points = lines['0']
    np.testing.assert_allclose(points[:, 1], _step(points[:, 0], [0.25, 0.75]))


def test_predictive_pit_from_scores_plots_no_band(ax: Axes) -> None:
    """The PITs of one dataset share one posterior and are dependent, so no band can claim a
    simultaneous level for them.
    """
    plotting.predictive_pit_from_scores(ax, np.random.default_rng(0).random((2, 30)))
    assert not ax.collections


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_pit_plots_its_scores_through_predictive_pit_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    replications, outcomes = _build_replications()
    plotting.predictive_pit(ax, replications, outcomes, np.random.default_rng(33), weights)
    rng = np.random.default_rng(33)
    pooled = prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)
    plotting.predictive_pit_from_scores(expected_ax, pooled, ['all outcomes'])
    assert_same_plot(ax, expected_ax)


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_coverage_plots_its_scores_through_coverage_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    replications, outcomes = _build_replications()
    plotting.predictive_coverage(ax, replications, outcomes, np.random.default_rng(32), weights)
    rng = np.random.default_rng(32)
    pooled = prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)
    annotations = {
        'ECE': float(prediction.coverage_error(pooled)[0]),
        'EACE': float(prediction.absolute_coverage_error(pooled)[0]),
    }
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = prediction.coverage(pooled, levels)  # (1, levels)
    plotting.coverage_from_scores(
        expected_ax, shares.T, levels, ['all outcomes'], annotations=annotations
    )
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# predictive checks
# =====================================================================================


def _read_intervals(ax: Axes) -> np.ndarray:
    """The (x, lower, upper) of each interval plotted as a vertical segment."""
    (segments,) = [artist for artist in ax.collections if isinstance(artist, LineCollection)]
    return np.array([[start[0], start[1], end[1]] for start, end in segments.get_segments()])


def _read_points(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each point set, by its label."""
    sets = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
    return {points.get_label(): np.asarray(points.get_offsets()) for points in sets}


def _read_observed(ax: Axes) -> np.ndarray:
    """The (x, y) points of every observed value, whether inside or outside, ordered by x."""
    points = np.concatenate(list(_read_points(ax).values()))
    return points[np.argsort(points[:, 0])]


def _build_check() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four datasets' observed statistics and intervals. Dataset 2 falls below its interval, and
    dataset 3 lies on its upper edge.
    """
    observed = np.array([3.0, 1.0, 2.0, 5.0])  # (b,)
    lower = np.array([2.5, 0.0, 2.5, 4.0])  # (b,)
    upper = np.array([4.0, 2.0, 3.5, 5.0])  # (b,)
    return observed, lower, upper


def test_predictive_check_from_scores_plots_each_interval_and_observed_value_sorted_by_the_observed(
    ax: Axes,
) -> None:
    """Sorted by the observed value, the datasets come in the order 1, 2, 0, 3."""
    plotting.predictive_check_from_scores(ax, *_build_check())
    expected = [[0, 0.0, 2.0], [1, 2.5, 3.5], [2, 2.5, 4.0], [3, 4.0, 5.0]]
    np.testing.assert_array_equal(_read_intervals(ax), expected)
    expected = [[0, 1.0], [1, 2.0], [2, 3.0], [3, 5.0]]
    np.testing.assert_array_equal(_read_observed(ax), expected)


def test_predictive_check_from_scores_marks_the_values_outside_and_counts_an_edge_inside(
    ax: Axes,
) -> None:
    """A value on its interval's edge counts as inside, as in prediction's coverage."""
    plotting.predictive_check_from_scores(ax, *_build_check())
    points = _read_points(ax)
    np.testing.assert_array_equal(points['Inside'], [[0, 1.0], [2, 3.0], [3, 5.0]])
    np.testing.assert_array_equal(points['Outside'], [[1, 2.0]])


def test_predictive_check_from_scores_leaves_out_a_dataset_with_a_nan(ax: Axes) -> None:
    """`predictive_p_value` gives an absent observed statistic NaN, and `measure_intervals` an
    absent one's interval, so either NaN leaves its dataset out.
    """
    observed, lower, upper = _build_check()
    observed[0] = np.nan
    upper[3] = np.nan
    plotting.predictive_check_from_scores(ax, observed, lower, upper)
    np.testing.assert_array_equal(_read_intervals(ax), [[0, 0.0, 2.0], [1, 2.5, 3.5]])
    np.testing.assert_array_equal(_read_observed(ax), [[0, 1.0], [1, 2.0]])


def test_predictive_check_from_scores_names_its_statistic_on_the_y_axis(ax: Axes) -> None:
    """One call plots one statistic, so its name labels the axis instead of a legend entry."""
    plotting.predictive_check_from_scores(ax, *_build_check(), statistic='Within-Group SD')
    assert ax.get_ylabel() == 'Within-Group SD'


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_check_plots_its_scores_through_predictive_check_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    """The interval at 90%, which a plot that ignored its level would plot at 95%."""
    replications, outcomes = _build_replications()
    replicated = replications.std(axis=2, ddof=1)  # (b, s)
    observed = outcomes.std(axis=1, ddof=1)  # (b,)
    plotting.predictive_check(ax, replicated, observed, weights, statistic='Outcome SD', level=0.9)
    lower, upper = summaries.measure_intervals(replicated[..., None], 0.9, weights)  # (b, 1) each
    outside = (observed < lower[:, 0]) | (observed > upper[:, 0])  # (b,)
    p_values = prediction.predictive_p_value(replicated[..., None], observed[:, None], weights)
    annotations = {'outside': float(outside.mean()), 'p-value': float(p_values.mean())}
    plotting.predictive_check_from_scores(
        expected_ax,
        observed,
        lower[:, 0],
        upper[:, 0],
        statistic='Outcome SD',
        annotations=annotations,
    )
    assert_same_plot(ax, expected_ax)


def test_predictive_check_plots_a_dataset_without_its_statistic_as_if_it_were_left_out(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """A padded batch marks a dataset without outcomes by a NaN statistic, which the plot
    leaves out, and so do the share outside and the mean p-value.
    """
    replications, outcomes = _build_replications()
    replicated = replications.std(axis=2, ddof=1)  # (b, s)
    observed = outcomes.std(axis=1, ddof=1)  # (b,)
    padded_replicated = np.concatenate([replicated, np.full((1, 40), np.nan)])  # (b + 1, s)
    padded_observed = np.append(observed, np.nan)  # (b + 1,)
    plotting.predictive_check(ax, padded_replicated, padded_observed)
    plotting.predictive_check(expected_ax, replicated, observed)
    assert_same_plot(ax, expected_ax)
