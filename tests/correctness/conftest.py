"""The fixtures that calibration's and recovery's tests share: posteriors with ties, the same
posteriors with an absent parameter, and invalid inputs.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def posteriors() -> tuple[np.ndarray, np.ndarray]:
    """Draws of 5 posteriors of 3 parameters and their ground truth,
    rounded to one decimal so ties are common.
    """
    rng = np.random.default_rng(13)
    draws = rng.standard_normal((5, 20, 3)).round(1)  # (b, s, p)
    ground_truth = rng.standard_normal((5, 3)).round(1)  # (b, p)
    return draws, ground_truth


@pytest.fixture(
    params=[
        pytest.param(True, id='draws padded with NaN'),
        pytest.param(False, id="draws left as a network's output"),
    ]
)
def absent(
    posteriors: tuple[np.ndarray, np.ndarray], request: pytest.FixtureRequest
) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the posteriors with parameter 2 absent from dataset 1,
    its draws NaN as a padded array holds them, or else left as a network's output.
    """
    draws = posteriors[0].copy()
    ground_truth = posteriors[1].copy()
    if request.param:
        draws[1, :, 2] = np.nan
    ground_truth[1, 2] = np.nan
    return draws, ground_truth


@pytest.fixture(
    params=[
        pytest.param(
            ('draws', np.nan, 'a draw'), id='a NaN draw of a present parameter: a failed sampler'
        ),
        pytest.param(('draws', np.inf, 'a draw'), id='an infinite draw'),
        pytest.param(('ground_truth', -np.inf, 'a ground truth'), id='an infinite ground truth'),
        pytest.param(('weights', np.nan, 'a weight'), id='a NaN weight'),
        pytest.param(('weights', np.inf, 'a weight'), id='an infinite weight'),
        pytest.param(('weights', -0.1, 'a weight'), id='a negative weight'),
    ]
)
def spoiled(
    posteriors: tuple[np.ndarray, np.ndarray], request: pytest.FixtureRequest
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str]:
    """Draws, ground truth and weights with one entry set to an invalid value,
    and the start of the message its refusal raises.
    """
    where, value, message = request.param
    draws = posteriors[0].copy()
    ground_truth = posteriors[1].copy()
    weights = np.ones((5, 20))  # (b, s)
    inputs = {'draws': draws, 'ground_truth': ground_truth, 'weights': weights}
    inputs[where].flat[0] = value
    return (draws, ground_truth, weights), message
