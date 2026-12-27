"""The fixtures that every plot's test shares: a fresh Axes under the Agg backend, and every
figure closed after the test, so none leaks into the next one. A plot's test fills a second
Axes through its `_from_scores` variant and reads back what both plot.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

# plot without a window, as CI does
matplotlib.use('Agg')


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close('all')


@pytest.fixture
def ax() -> Axes:
    _, ax = plt.subplots()
    return ax


@pytest.fixture
def expected_ax() -> Axes:
    _, ax = plt.subplots()
    return ax


def _create_axes(count: int) -> list[Axes]:
    """Axes in figures of their own, so that each shows every axis label, as a row of cells to
    fill in one call.
    """
    axes = []
    for _ in range(count):
        _, ax = plt.subplots()
        axes += [ax]
    return axes


@pytest.fixture
def create_axes() -> Callable[[int], list[Axes]]:
    return _create_axes


def _read_plot(ax: Axes) -> tuple[list[str], list[np.ndarray]]:
    """Everything plotted on an Axes: its axis labels and scales, its texts and the label of each
    line and collection, then each text's position, each line's points and color, each
    collection's points, paths and colors and each bar's corners and color.
    """
    words = [ax.get_xlabel(), ax.get_ylabel(), ax.get_xscale(), ax.get_yscale()]
    words += [text.get_text() for text in ax.texts]
    arrays = [np.asarray(text.get_position()) for text in ax.texts]
    for line in ax.get_lines():
        words += [line.get_label()]
        arrays += [line.get_xydata(), np.asarray(to_rgba(line.get_color()))]
    for collection in ax.collections:
        words += [collection.get_label()]
        arrays += [np.asarray(collection.get_offsets())]
        arrays += [path.vertices for path in collection.get_paths()]
        arrays += [collection.get_facecolor(), collection.get_edgecolor()]
    for patch in ax.patches:
        arrays += [patch.get_bbox().get_points(), np.asarray(patch.get_facecolor())]
    return words, arrays


def _assert_same_plot(actual: Axes, expected: Axes) -> None:
    """The words match exactly, and the points up to the noise of a batch of another size, whose
    sums run in another order.
    """
    actual_words, actual_arrays = _read_plot(actual)
    expected_words, expected_arrays = _read_plot(expected)
    assert actual_words == expected_words
    assert len(actual_arrays) == len(expected_arrays)
    for actual_array, expected_array in zip(actual_arrays, expected_arrays):
        np.testing.assert_allclose(actual_array, expected_array, rtol=1e-12)


@pytest.fixture
def assert_same_plot() -> Callable[[Axes, Axes], None]:
    return _assert_same_plot
