"""The look's seam: every public plot sets its look on its own Axes, never through matplotlib's
global rcParams, so a caller's other figures keep theirs.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayesvet import correctness, plotting

LEVELS = np.array([0.5, 0.9])  # (l,)


def _draw_sbc() -> None:
    ranks = np.random.default_rng(0).random((20, 2))  # (b, p)
    bands = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(1))
    _, ax = plt.subplots()
    plotting.sbc(ax, bands, annotations={'coverage error': 0.01})


def _draw_coverage() -> None:
    _, ax = plt.subplots()
    plotting.coverage(ax, np.tile(LEVELS[:, None], (1, 2)), LEVELS, annotations={'error': 0.0})


def _draw_recovery() -> None:
    _, ax = plt.subplots()
    plotting.recovery(ax, np.zeros((3, 2)), np.ones((3, 2)), annotations={'bias': 0.1})


def _draw_agreement() -> None:
    _, ax = plt.subplots()
    plotting.agreement(ax, np.zeros((3, 2)), np.ones((3, 2)), annotations={'r': 0.9})


def _draw_comparison() -> None:
    plotting.comparison(['NUTS', 'ADVI'], ['Coverage'])


def _draw_legend() -> None:
    figure, axes = plotting.comparison(['NUTS'], ['Coverage'])
    plotting.coverage(axes[0, 0], np.tile(LEVELS[:, None], (1, 2)), LEVELS)
    plotting.legend(figure)


@pytest.mark.parametrize(
    'draw',
    [
        pytest.param(_draw_sbc, id='sbc'),
        pytest.param(_draw_coverage, id='coverage'),
        pytest.param(_draw_recovery, id='recovery'),
        pytest.param(_draw_agreement, id='agreement'),
        pytest.param(_draw_comparison, id='comparison'),
        pytest.param(_draw_legend, id='legend'),
    ],
)
def test_each_plot_leaves_the_rcparams_unchanged(draw) -> None:
    before = dict(matplotlib.rcParams)
    draw()
    assert dict(matplotlib.rcParams) == before
