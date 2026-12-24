"""The fixtures that every plot's test shares: a fresh Axes under the Agg backend, and every
figure closed after the test, so none leaks into the next one. A plot's test fills a second
Axes through its `_from_scores` form and reads back what both draw.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

# draw without a window, as CI does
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


def _read_drawing(ax: Axes) -> tuple[list[str], list[np.ndarray]]:
    """Everything an Axes draws: its axis labels and scales, its texts and the label of each line
    and collection, then each line's points and each collection's points and paths.
    """
    words = [ax.get_xlabel(), ax.get_ylabel(), ax.get_xscale(), ax.get_yscale()]
    words += [text.get_text() for text in ax.texts]
    arrays = []
    for line in ax.get_lines():
        words += [line.get_label()]
        arrays += [line.get_xydata()]
    for collection in ax.collections:
        words += [collection.get_label()]
        arrays += [np.asarray(collection.get_offsets())]
        arrays += [path.vertices for path in collection.get_paths()]
    return words, arrays


def _assert_same_drawing(actual: Axes, expected: Axes) -> None:
    """The words match exactly, and the points up to the noise of a batch of another size, whose
    sums run in another order.
    """
    actual_words, actual_arrays = _read_drawing(actual)
    expected_words, expected_arrays = _read_drawing(expected)
    assert actual_words == expected_words
    assert len(actual_arrays) == len(expected_arrays)
    for actual_array, expected_array in zip(actual_arrays, expected_arrays):
        np.testing.assert_allclose(actual_array, expected_array, rtol=1e-12)


@pytest.fixture
def assert_same_drawing() -> Callable[[Axes, Axes], None]:
    return _assert_same_drawing
