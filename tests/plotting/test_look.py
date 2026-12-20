"""The look's seams: every public plot labels its parameters or rows by the names given, writes
only the scores given, and sets its look on its own Axes, never through matplotlib's global
rcParams, so a caller's other figures keep theirs.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest
from matplotlib.axes import Axes

from bayesvet import correctness, plotting

LEVELS = np.array([0.5, 0.9])  # (l,)

# =====================================================================================
# the cells
# =====================================================================================
# each draws four parameters or rows, the last absent from every dataset


def _draw_sbc(ax: Axes, **options) -> None:
    ranks = np.random.default_rng(0).random((20, 4))  # (b, p)
    ranks[:, 3] = np.nan
    bands = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(1))
    plotting.sbc(ax, bands, **options)


def _draw_coverage(ax: Axes, **options) -> None:
    """Calibrated coverage."""
    shares = np.tile(LEVELS[:, None], (1, 4))  # (l, p)
    shares[:, 3] = np.nan
    plotting.coverage(ax, shares, LEVELS, **options)


def _draw_recovery(ax: Axes, **options) -> None:
    """Perfect estimates."""
    ground_truth = np.random.default_rng(2).normal(size=(10, 4))  # (b, p)
    ground_truth[:, 3] = np.nan
    plotting.recovery(ax, ground_truth, ground_truth, **options)


def _draw_agreement(ax: Axes, **options) -> None:
    """A candidate in agreement with its reference."""
    rng = np.random.default_rng(3)
    mean_difference = rng.normal(scale=0.1, size=(10, 4))  # (b, p)
    sigma_ratio = np.exp(rng.normal(scale=0.1, size=(10, 4)))  # (b, p)
    mean_difference[:, 3] = np.nan
    sigma_ratio[:, 3] = np.nan
    plotting.agreement(ax, mean_difference, sigma_ratio, **options)


def _draw_distance(ax: Axes, **options) -> None:
    """Without a null, whose line takes its own label, not a name."""
    distances = np.random.default_rng(5).uniform(0.02, 0.1, size=(10, 4))  # (b, p)
    distances[:, 3] = np.nan
    plotting.distance(ax, distances, **options)


def _draw_pit(ax: Axes, **options) -> None:
    pit = np.random.default_rng(4).random((4, 30))  # (b, n)
    pit[3] = np.nan
    plotting.pit(ax, pit, **options)


def _draw_predictive_check(ax: Axes, **options) -> None:
    """One statistic of three datasets, which draws no names."""
    observed = np.array([1.0, 2.0, 3.0])  # (b,)
    plotting.predictive_check(ax, observed, observed - 1, observed + 1, **options)


NAMED = [
    pytest.param(_draw_sbc, id='sbc'),
    pytest.param(_draw_coverage, id='coverage'),
    pytest.param(_draw_recovery, id='recovery'),
    pytest.param(_draw_agreement, id='agreement'),
    pytest.param(_draw_distance, id='distance'),
    pytest.param(_draw_pit, id='pit'),
]

CELLS = NAMED + [pytest.param(_draw_predictive_check, id='predictive_check')]


@pytest.mark.parametrize('draw', NAMED)
def test_the_names_label_the_present_parameters_or_rows(ax: Axes, draw) -> None:
    draw(ax, names=['α', 'β₁', 'β₂', 'σ'])
    _, labels = ax.get_legend_handles_labels()
    assert labels == ['α', 'β₁', 'β₂']


@pytest.mark.parametrize('draw', CELLS)
def test_the_annotations_are_written_with_their_values(ax: Axes, draw) -> None:
    """No plot annotates by default, so every number drawn is one the caller passed."""
    draw(ax, annotations={'coverage error': -0.0123, 'absolute coverage error': 0.0456})
    text = '\n'.join(written.get_text() for written in ax.texts)
    assert 'coverage error = -0.012' in text
    assert 'absolute coverage error = 0.046' in text


@pytest.mark.parametrize('draw', CELLS)
def test_no_annotations_write_no_text(ax: Axes, draw) -> None:
    draw(ax)
    assert not ax.texts


# =====================================================================================
# global settings
# =====================================================================================


@pytest.mark.parametrize('draw', CELLS)
def test_each_cell_leaves_the_rcparams_unchanged(ax: Axes, draw) -> None:
    before = dict(matplotlib.rcParams)
    draw(ax, annotations={'error': 0.01})
    assert dict(matplotlib.rcParams) == before


def _draw_comparison() -> None:
    plotting.comparison(['NUTS', 'ADVI'], ['Coverage'])


def _draw_legend() -> None:
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    _draw_coverage(axes[0, 0])
    plotting.legend(figure)


@pytest.mark.parametrize(
    'draw',
    [
        pytest.param(_draw_comparison, id='comparison'),
        pytest.param(_draw_legend, id='legend'),
    ],
)
def test_the_layout_leaves_the_rcparams_unchanged(draw) -> None:
    before = dict(matplotlib.rcParams)
    draw()
    assert dict(matplotlib.rcParams) == before
