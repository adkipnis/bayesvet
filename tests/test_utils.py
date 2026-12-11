"""The utils module's seams: each posterior's weighted mean and SD, the weights they refuse, and
the log-sum-exp.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from bayesvet import utils


def test_equal_weights_give_the_sd_with_ddof_1() -> None:
    draws = np.random.default_rng(0).standard_normal((4, 20, 3))  # (b, s, p)
    weights = np.full((4, 20), 0.3)  # (b, s)
    sds = utils.measure_sd(draws, weights)
    np.testing.assert_allclose(sds, draws.std(axis=1, ddof=1))


def test_the_weighted_mean_and_sd_of_four_draws_match_their_values_worked_by_hand() -> None:
    """Draws 0, 1, 2, 3 weighted 0.1 to 0.4 have the mean 0.2 + 0.6 + 1.2 = 2 and the weighted sum
    of squares 0.4 + 0.2 + 0 + 0.4 = 1, which over 1 - Σw² = 0.7 gives the variance 1/0.7.
    The denominator 1 - 1/s of ddof=1 would give 1/0.75.
    """
    draws = np.array([[[0.0], [1.0], [2.0], [3.0]]])  # (b, s, p)
    weights = np.array([[0.1, 0.2, 0.3, 0.4]])  # (b, s)
    assert utils.measure_mean(draws, weights) == pytest.approx(np.array([[2.0]]))
    assert utils.measure_sd(draws, weights) == pytest.approx(np.sqrt([[1 / 0.7]]))


@pytest.mark.parametrize(
    'weights',
    [
        pytest.param(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), id='all 0'),
        pytest.param(np.array([[1.0, 2.0, 3.0], [0.0, 5.0, 0.0]]), id='on one draw'),
    ],
)
def test_weights_resting_on_fewer_than_2_draws_raise(weights: np.ndarray) -> None:
    """They mark a failed importance sampler, whose summaries would be NaN, read as an absent
    parameter, or rest on one draw.
    """
    draws = np.zeros((2, 3, 1))  # (b, s, p)
    with pytest.raises(ValueError, match='fewer than 2 draws'):
        utils.measure_mean(draws, weights)


def test_a_posterior_of_one_draw_has_no_sd_and_raises() -> None:
    """Its SD with ddof=1 is NaN, which would read as an absent parameter."""
    draws = np.zeros((1, 1, 1))  # (b, s, p)
    with pytest.raises(ValueError, match='one draw'):
        utils.measure_sd(draws)


def test_weights_that_lack_a_leading_axis_of_the_draws_raise() -> None:
    """Weights per dataset beside draws per group would broadcast against the groups,
    and with as many groups as datasets they would give a wrong mean without an error.
    """
    draws = np.zeros((3, 3, 4, 1))  # (b, m, s, p)
    weights = np.ones((3, 4))  # (b, s)
    with pytest.raises(ValueError, match='shape'):
        utils.measure_mean(draws, weights)


def test_draws_of_groups_give_the_sds_of_their_reshape_to_one_posterior_per_group() -> None:
    """The mean and SD read the draws on axis -2, so (b, m, s, p) draws of m groups per dataset
    need no reshape to (b × m, s, p).
    """
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((2, 3, 20, 2))  # (b, m, s, p)
    weights = rng.random((2, 3, 20))  # (b, m, s)
    sds = utils.measure_sd(draws, weights)  # (b, m, p)
    flat = utils.measure_sd(draws.reshape(6, 20, 2), weights.reshape(6, 20))  # (b × m, p)
    np.testing.assert_array_equal(sds, flat.reshape(2, 3, 2))


# =====================================================================================
# the log-sum-exp
# =====================================================================================

VALUES = np.random.default_rng(0).normal(-3.0, 2.0, size=(2, 100, 20))  # (b, s, k)
WEIGHTS = np.random.default_rng(1).uniform(0.5, 1.5, size=(2, 100))  # (b, s)
WEIGHTS[:, :10] = 0.0


def _with(index: tuple, value: float) -> np.ndarray:
    changed = VALUES.copy()
    changed[index] = value
    return changed


@pytest.mark.parametrize(
    'values, weights',
    [
        pytest.param(VALUES, None, id='unweighted'),
        pytest.param(VALUES, WEIGHTS / WEIGHTS.sum(axis=1, keepdims=True), id='weighted'),
        pytest.param(VALUES - 1_000, None, id='values whose exp underflows without a shift'),
        pytest.param(_with((0, slice(None), 3), -np.inf), None, id='a column of -inf'),
        pytest.param(_with((0, slice(None), 3), np.nan), None, id='a column of NaN'),
        pytest.param(_with((0, 5, 3), 1_000.0), WEIGHTS, id='a draw of weight 0 that overflows'),
        pytest.param(_with((0, 5, 3), -np.inf), WEIGHTS, id='a draw of weight 0 at -inf'),
    ],
)
def test_log_sum_exp_matches_scipy_up_to_rounding(
    values: np.ndarray, weights: np.ndarray | None
) -> None:
    """`log_sum_exp` follows PyTorch's steps, where scipy's takes more passes for precision."""
    scipy_weights = None if weights is None else weights[:, :, None]  # (b, s, 1)
    with np.errstate(divide='ignore'):
        expected = logsumexp(values, axis=1, b=scipy_weights)  # (b, k)
    sums = utils.log_sum_exp(values, weights)  # (b, k)
    np.testing.assert_allclose(sums, expected, rtol=1e-10, atol=1e-12)


def test_chunks_of_columns_give_the_log_sum_exp_of_one_chunk(monkeypatch) -> None:
    """Chunks of 3 of the 20 columns give each column the sum it gets as one chunk."""
    whole = utils.log_sum_exp(VALUES, WEIGHTS)  # (b, k)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 300)
    chunked = utils.log_sum_exp(VALUES, WEIGHTS)  # (b, k)
    np.testing.assert_array_equal(chunked, whole)
