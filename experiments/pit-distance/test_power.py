"""Tests the errors and the power of the simulation. Run by hand from the repo root:

uv run --group experiments pytest experiments/pit-distance
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))  # power.py is a script, not a package module

import power


@pytest.mark.parametrize(
    ('error', 'expected'),
    [
        pytest.param('control', stats.norm(0, 1), id='no error'),
        pytest.param('shift', stats.norm(0.1, 1), id='shifted up by 0.1 SDs'),
        pytest.param('lower', stats.norm(-0.1, 1), id='shifted down by 0.1 SDs'),
        pytest.param('narrow', stats.norm(0, 0.85), id='too narrow'),
        pytest.param('wide', stats.norm(0, 1 / 0.85), id='too wide'),
        pytest.param('cut', stats.truncnorm(-np.inf, stats.norm.ppf(0.95)), id='upper 5% missing'),
    ],
)
def test_each_error_gives_the_candidate_its_distribution(
    error: power.TailError, expected: stats.rv_continuous, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(power, 'PAIRS', 100)
    candidate, reference = power._sample_log_scales(error, np.random.default_rng(1))
    assert stats.kstest(candidate.ravel(), expected.cdf).pvalue > 0.01
    assert stats.kstest(reference.ravel(), stats.norm.cdf).pvalue > 0.01


@pytest.mark.parametrize(
    ('error', 'weight', 'shift'),
    [
        pytest.param('control', 0.5, 0, id='no error'),
        pytest.param('shift', 0.5, 0.2, id='shifted up by 0.2'),
        pytest.param('weights', 0.55, 0, id='55% in the upper mode'),
    ],
)
def test_each_error_gives_the_candidate_its_modes(
    error: power.ModeError, weight: float, shift: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(power, 'PAIRS', 100)
    candidate, reference = power._sample_modes(error, 6.0, np.random.default_rng(1))

    def expected(x: np.ndarray, weight: float, shift: float) -> np.ndarray:
        lower = stats.norm.cdf(x, -3 + shift)
        return weight * stats.norm.cdf(x, 3 + shift) + (1 - weight) * lower

    assert stats.kstest(candidate.ravel(), expected, args=(weight, shift)).pvalue > 0.01
    assert stats.kstest(reference.ravel(), expected, args=(0.5, 0)).pvalue > 0.01


def test_the_power_is_the_share_of_pairs_above_the_threshold_of_the_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(power, 'PAIRS', 100)
    monkeypatch.setattr(power, 'RESAMPLES', 100)
    ranks = np.arange(100.0)  # (b,), whose 95% quantile lies between 94 and 95
    null = pd.DataFrame({'error': 'null', 'pit': ranks, 'w1': ranks})
    # the PIT distance scores 80 of the 100 pairs above the threshold, and W1 scores 5
    shifted = pd.DataFrame({'error': 'shift', 'pit': ranks + 75, 'w1': ranks})
    scores = pd.concat([null, shifted]).assign(marginal='tails', setting=1.0)
    row = power.measure_power(scores).iloc[0]
    assert (row['pit'], row['w1'], row['difference']) == (80, 5, 75)
    assert row['verdict'] == 'better'
