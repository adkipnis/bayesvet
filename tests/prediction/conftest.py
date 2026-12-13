"""The fixtures that the tests of draws and means share: the same predictions with an absent
outcome, and invalid inputs. Each test module defines the `predictions` they read.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def absent(predictions: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the predictions with outcome 3 of dataset 0 absent,
    as a padded row whose draws are NaN as well.
    """
    draws = predictions[0].copy()
    outcomes = predictions[1].copy()
    draws[0, :, 3] = np.nan
    outcomes[0, 3] = np.nan
    return draws, outcomes


@pytest.fixture(
    params=[
        pytest.param(
            ('draws', np.nan, 'outcome is not finite'), id='a NaN draw of a present outcome'
        ),
        pytest.param(
            ('draws', np.inf, 'outcome is not finite'), id='an infinite draw of a present outcome'
        ),
        pytest.param(('outcomes', np.inf, 'outcome is infinite'), id='an infinite outcome'),
        pytest.param(('weights', np.nan, 'a weight'), id='a NaN weight'),
        pytest.param(('weights', np.inf, 'a weight'), id='an infinite weight'),
        pytest.param(('weights', -0.1, 'a weight'), id='a negative weight'),
    ]
)
def spoiled(
    predictions: tuple[np.ndarray, np.ndarray], request: pytest.FixtureRequest
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str]:
    """Draws, outcomes and weights with one entry set to an invalid value,
    and a phrase of the message its refusal raises.
    """
    where, value, message = request.param
    draws = predictions[0].copy()
    outcomes = predictions[1].copy()
    weights = np.ones(draws.shape[:-1])  # (b, s)
    inputs = {'draws': draws, 'outcomes': outcomes, 'weights': weights}
    inputs[where].flat[0] = value
    return (draws, outcomes, weights), message
