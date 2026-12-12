"""The utils module's seams: each posterior's weighted mean and SD, and the weights and draws
it refuses.
"""

from __future__ import annotations

import numpy as np
import pytest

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


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(np.nan, id='NaN, which both the largest and the smallest draw carry'),
        pytest.param(np.inf, id='+inf, which the largest draw carries'),
        pytest.param(-np.inf, id='-inf, which only the smallest draw carries'),
    ],
)
def test_a_non_finite_draw_of_a_present_parameter_raises(value: float) -> None:
    """`refuse_invalid` reads each posterior's largest and smallest draw, not every draw."""
    draws = np.zeros((1, 3, 2))  # (b, s, p)
    draws[0, 1, 0] = value
    ground_truth = np.zeros((1, 2))  # (b, p)
    with pytest.raises(ValueError, match='not finite'):
        utils.refuse_invalid(draws, ground_truth)
