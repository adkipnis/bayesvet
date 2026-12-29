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


@pytest.mark.parametrize('freedom', [np.inf, 3.0])
@pytest.mark.parametrize(('error', 'shift'), [('control', 0), ('shift', 0.1)])
def test_each_error_gives_the_candidate_its_t_distribution(
    error: power.TError, shift: float, freedom: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Infinite degrees of freedom give a normal."""
    monkeypatch.setattr(power, 'PAIRS', 100)
    candidate, reference = power._sample_t(error, freedom, np.random.default_rng(1))
    assert stats.kstest(candidate.ravel(), stats.t(freedom, loc=shift).cdf).pvalue > 0.01
    assert stats.kstest(reference.ravel(), stats.t(freedom).cdf).pvalue > 0.01


def test_both_versions_of_w1_score_the_same_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(power, 'PAIRS', 5)
    stream = [1]
    scores = power._score_cell(('modes', 6.0, 'shift', stream))
    _, reference = power._sample_modes('shift', 6.0, np.random.default_rng(stream))
    sds = reference[:, :, 0].std(axis=1, ddof=1)  # (b,)
    np.testing.assert_allclose(scores['w1_parameter'], scores['w1_reference_sds'] * sds)


def test_the_power_is_the_share_of_pairs_above_the_threshold_of_the_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(power, 'PAIRS', 100)
    monkeypatch.setattr(power, 'RESAMPLES', 100)
    ranks = np.arange(100.0)  # (b,), whose 95% quantile lies between 94 and 95
    lifted = ranks + 75  # (b,), of which 80 lie above that threshold (and 5 of the ranks)
    null = pd.DataFrame({'pit': ranks, 'w1_parameter': ranks, 'w1_reference_sds': ranks})
    shifted = pd.DataFrame({'pit': lifted, 'w1_parameter': ranks, 'w1_reference_sds': lifted})
    scores = pd.concat([null.assign(error='null'), shifted.assign(error='shift')])
    table = power.measure_power(scores.assign(marginal='tails', setting=1.0)).set_index('w1_units')
    assert list(table['pit']) == [80, 80]
    assert table['w1'].to_dict() == {'parameter': 5, 'reference_sds': 80}
    assert table['difference'].to_dict() == {'parameter': 75, 'reference_sds': 0}
    assert table['verdict'].to_dict() == {'parameter': 'better', 'reference_sds': 'equivalent'}
