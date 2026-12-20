"""The fixtures that every plot's test shares: a fresh Axes under the Agg backend, and every
figure closed after the test, so none leaks into the next one.
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib
import matplotlib.pyplot as plt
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
