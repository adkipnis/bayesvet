"""The summaries module's seams: each posterior's weighted mean and SD, and the weights they
refuse.
"""

from __future__ import annotations

import numpy as np
import pytest

from bayesvet import summaries


def test_equal_weights_give_the_sd_with_ddof_1() -> None:
    draws = np.random.default_rng(0).standard_normal((4, 20, 3))  # (b, s, p)
    weights = np.full((4, 20), 0.3)  # (b, s)
    sds = summaries.measure_sd(draws, weights)
    np.testing.assert_allclose(sds, draws.std(axis=1, ddof=1))


def test_the_weighted_mean_and_sd_of_four_draws_match_their_values_worked_by_hand() -> None:
    """Draws 0, 1, 2, 3 weighted 0.1 to 0.4 have the mean 0.2 + 0.6 + 1.2 = 2 and the weighted sum
    of squares 0.4 + 0.2 + 0 + 0.4 = 1, which over 1 - Σw² = 0.7 gives the variance 1/0.7.
    The denominator 1 - 1/s of ddof=1 would give 1/0.75.
    """
    draws = np.array([[[0.0], [1.0], [2.0], [3.0]]])  # (b, s, p)
    weights = np.array([[0.1, 0.2, 0.3, 0.4]])  # (b, s)
    assert summaries.measure_mean(draws, weights) == pytest.approx(np.array([[2.0]]))
    assert summaries.measure_sd(draws, weights) == pytest.approx(np.sqrt([[1 / 0.7]]))


def test_a_posterior_whose_weights_are_all_0_raises() -> None:
    """Its weights would drop every draw, and its NaN summaries would read as an absent
    parameter.
    """
    draws = np.zeros((2, 3, 1))  # (b, s, p)
    weights = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])  # (b, s)
    with pytest.raises(ValueError, match='all 0'):
        summaries.measure_mean(draws, weights)


@pytest.mark.parametrize(
    ('draws', 'weights'),
    [
        pytest.param(np.zeros((1, 3, 1)), np.array([[0.0, 5.0, 0.0]]), id='weights on one draw'),
        pytest.param(np.zeros((1, 1, 1)), None, id='a single draw'),
    ],
)
def test_a_posterior_resting_on_one_draw_has_no_sd_and_raises(
    draws: np.ndarray, weights: np.ndarray | None
) -> None:
    """Its 1 - Σw² is 0, and its NaN SD would read as an absent parameter."""
    with pytest.raises(ValueError, match='one draw'):
        summaries.measure_sd(draws, weights)
