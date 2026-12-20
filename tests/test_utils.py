"""The utils module's seams: the draws it refuses and the absent parameters it finds in draws."""

from __future__ import annotations

import numpy as np
import pytest

from bayesvet import utils


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(np.nan, id='NaN'),
        pytest.param(np.inf, id='+inf'),
        pytest.param(-np.inf, id='-inf'),
    ],
)
def test_a_non_finite_draw_of_a_present_parameter_raises(value: float) -> None:
    """`refuse_invalid` reads each posterior's sum, which any of them makes non-finite."""
    draws = np.zeros((1, 3, 2))  # (b, s, p)
    draws[0, 1, 0] = value
    ground_truth = np.zeros((1, 2))  # (b, p)
    with pytest.raises(ValueError, match='not finite'):
        utils.refuse_invalid(draws, ground_truth)


DRAWS = np.random.default_rng(1).standard_normal((5, 20, 3))  # (b, s, p)


def test_chunks_of_shortlisted_parameters_find_the_absent_ones(monkeypatch) -> None:
    """Chunks of 1 of the 3 parameters whose first draw is NaN mark absent only the two whose every
    draw is NaN.
    """
    draws = DRAWS.copy()
    draws[0, :, 1] = np.nan
    draws[3, :, 2] = np.nan
    draws[4, 0, 0] = np.nan
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 20)
    expected = np.zeros((5, 3), dtype=bool)  # (b, p)
    expected[0, 1] = True
    expected[3, 2] = True
    np.testing.assert_array_equal(utils.find_absent_in_draws(draws), expected)
