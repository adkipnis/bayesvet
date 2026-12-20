"""The seams of prediction's plots: what `pit` and `predictive_check` draw on the Axes they are
given, read back from its lines and point sets.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection

from bayesvet import plotting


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


DIFFERENCE = [
    pytest.param(True, id='the difference from the uniform'),
    pytest.param(False, id='the ECDF'),
]


@pytest.mark.parametrize('difference', DIFFERENCE)
def test_pit_draws_the_ecdf_of_each_row(ax: Axes, difference: bool) -> None:
    pit = np.array([[0.25, 0.75, 0.5], [0.9, 0.1, 0.5]])  # (b, n)
    plotting.pit(ax, pit, difference=difference)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1']
    for points, jumps in zip(lines.values(), [[0.25, 0.5, 0.75], [0.1, 0.5, 0.9]]):
        x = points[:, 0]
        shift = x if difference else 0
        np.testing.assert_allclose(points[:, 1], _step(x, jumps) - shift)


def test_pit_leaves_out_an_absent_outcome_and_a_row_without_outcomes(ax: Axes) -> None:
    """A padded batch marks an absent outcome by a NaN PIT, so row 0 still reaches 1 over its two
    outcomes and row 1, which holds none, draws no line.
    """
    pit = np.array([[0.25, np.nan, 0.75], [np.nan, np.nan, np.nan]])  # (b, n)
    plotting.pit(ax, pit, difference=False)
    lines = _read_lines(ax)
    assert list(lines) == ['0']
    points = lines['0']
    np.testing.assert_allclose(points[:, 1], _step(points[:, 0], [0.25, 0.75]))


def test_pit_draws_no_band(ax: Axes) -> None:
    """The PITs of one dataset share one posterior and are dependent, so no band can claim a
    simultaneous level for them.
    """
    plotting.pit(ax, np.random.default_rng(0).random((2, 30)))
    assert not ax.collections


def _read_intervals(ax: Axes) -> np.ndarray:
    """The (x, lower, upper) of each interval drawn as a vertical segment."""
    (segments,) = [drawn for drawn in ax.collections if isinstance(drawn, LineCollection)]
    return np.array([[start[0], start[1], end[1]] for start, end in segments.get_segments()])


def _read_observed(ax: Axes) -> np.ndarray:
    """The (x, y) points of every observed value, whether inside or outside, ordered by x."""
    sets = [drawn for drawn in ax.collections if isinstance(drawn, PathCollection)]
    points = np.concatenate([np.asarray(drawn.get_offsets()) for drawn in sets])
    return points[np.argsort(points[:, 0])]


def _build_check() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four datasets' observed statistics and intervals. Dataset 2 falls below its interval, and
    dataset 3 lies on its upper edge.
    """
    observed = np.array([3.0, 1.0, 2.0, 5.0])  # (b,)
    lower = np.array([2.5, 0.0, 2.5, 4.0])  # (b,)
    upper = np.array([4.0, 2.0, 3.5, 5.0])  # (b,)
    return observed, lower, upper


def test_predictive_check_draws_each_interval_and_observed_value_sorted_by_the_observed(
    ax: Axes,
) -> None:
    """Sorted by the observed value, the datasets come in the order 1, 2, 0, 3."""
    plotting.predictive_check(ax, *_build_check())
    expected = [[0, 0.0, 2.0], [1, 2.5, 3.5], [2, 2.5, 4.0], [3, 4.0, 5.0]]
    np.testing.assert_array_equal(_read_intervals(ax), expected)
    expected = [[0, 1.0], [1, 2.0], [2, 3.0], [3, 5.0]]
    np.testing.assert_array_equal(_read_observed(ax), expected)


def _read_points(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each point set, by its label."""
    sets = [drawn for drawn in ax.collections if isinstance(drawn, PathCollection)]
    return {drawn.get_label(): np.asarray(drawn.get_offsets()) for drawn in sets}


def test_predictive_check_marks_the_values_outside_and_counts_an_edge_inside(ax: Axes) -> None:
    """A value on its interval's edge counts as inside, as in prediction's coverage."""
    plotting.predictive_check(ax, *_build_check())
    points = _read_points(ax)
    np.testing.assert_array_equal(points['Inside'], [[0, 1.0], [2, 3.0], [3, 5.0]])
    np.testing.assert_array_equal(points['Outside'], [[1, 2.0]])


def test_predictive_check_leaves_out_a_dataset_with_a_nan(ax: Axes) -> None:
    """`predictive_p_value` gives an absent observed statistic NaN, and `measure_intervals` an
    absent one's interval, so either NaN leaves its dataset out.
    """
    observed, lower, upper = _build_check()
    observed[0] = np.nan
    upper[3] = np.nan
    plotting.predictive_check(ax, observed, lower, upper)
    np.testing.assert_array_equal(_read_intervals(ax), [[0, 0.0, 2.0], [1, 2.5, 3.5]])
    np.testing.assert_array_equal(_read_observed(ax), [[0, 1.0], [1, 2.0]])


def test_predictive_check_names_its_statistic_on_the_y_axis(ax: Axes) -> None:
    """One call draws one statistic, so its name labels the axis instead of a legend entry."""
    plotting.predictive_check(ax, *_build_check(), statistic='Within-Group SD')
    assert ax.get_ylabel() == 'Within-Group SD'
