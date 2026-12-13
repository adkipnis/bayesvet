"""The means module's seams: RMSE, R², the Brier score and AUC, each on the predictive mean of b
datasets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import UndefinedMetricWarning

from bayesvet import prediction

FIXTURES = Path(__file__).parent.parent / 'fixtures'

# two draws of four continuous outcomes, whose means are [1, 3, 3, 3] unweighted and [1, 3, 3, 4]
# weighted
CONTINUOUS = (
    np.array([[[1.0, 3.0, 3.0, 1.0], [1.0, 3.0, 3.0, 5.0]]]),  # (b, s, n)
    np.array([[1.0, 2.0, 3.0, 4.0]]),  # (b, n)
)
# two draws of four binary outcomes, whose means are [.2, .6, .6, .8] unweighted and
# [.2, .6, .8, .8] weighted
BINARY = (
    np.array([[[0.2, 0.6, 0.2, 0.8], [0.2, 0.6, 1.0, 0.8]]]),  # (b, s, n)
    np.array([[0.0, 0.0, 1.0, 1.0]]),  # (b, n)
)
WEIGHTS = np.array([[1.0, 3.0]])  # (b, s)

HAND_SCORES = [
    pytest.param(prediction.rmse, CONTINUOUS, None, np.sqrt(2 / 4), id='rmse unweighted: √(2/4)'),
    pytest.param(prediction.rmse, CONTINUOUS, WEIGHTS, 0.5, id='rmse weighted: √(1/4)'),
    pytest.param(prediction.r2, CONTINUOUS, None, 0.6, id='r2 unweighted: 1 - 2/5'),
    pytest.param(prediction.r2, CONTINUOUS, WEIGHTS, 0.8, id='r2 weighted: 1 - 1/5'),
    pytest.param(
        prediction.brier, BINARY, None, 0.15, id='brier unweighted: (.04 + .36 + .16 + .04)/4'
    ),
    pytest.param(
        prediction.brier, BINARY, WEIGHTS, 0.12, id='brier weighted: (.04 + .36 + .04 + .04)/4'
    ),
    pytest.param(
        prediction.auc, BINARY, None, 0.875, id='auc unweighted: (1 + 1 + 1 + 1/2)/4, one tie'
    ),
    pytest.param(prediction.auc, BINARY, WEIGHTS, 1.0, id='auc weighted: 4/4'),
]


@pytest.mark.parametrize(('score', 'inputs', 'weights', 'expected'), HAND_SCORES)
def test_the_scores_of_a_few_outcomes_match_their_values_worked_by_hand(
    score, inputs: tuple[np.ndarray, np.ndarray], weights: np.ndarray | None, expected: float
) -> None:
    draws, outcomes = inputs
    assert score(draws, outcomes, weights) == pytest.approx([expected])


def test_the_brier_score_per_outcome_is_the_squared_error_of_a_point_prediction() -> None:
    predictions = np.array([[[0.2, 0.6, 0.6, 0.8]]])  # (b, s, n)
    _, outcomes = BINARY
    scores = prediction.brier(predictions, outcomes, pointwise=True)
    assert scores == pytest.approx(np.array([[0.04, 0.36, 0.16, 0.04]]))


POINT_SCORES = [
    pytest.param(prediction.rmse, CONTINUOUS, np.sqrt(2 / 4), id='rmse'),
    pytest.param(prediction.r2, CONTINUOUS, 0.6, id='r2'),
    pytest.param(prediction.brier, BINARY, 0.15, id='brier'),
    pytest.param(prediction.auc, BINARY, 0.875, id='auc'),
]


@pytest.mark.parametrize(('score', 'inputs', 'expected'), POINT_SCORES)
def test_one_draw_scores_a_point_prediction_as_its_value_worked_by_hand(
    score, inputs: tuple[np.ndarray, np.ndarray], expected: float
) -> None:
    """A method that is not Bayesian enters its predictions as one draw, here the unweighted
    means of the two draws above.
    """
    draws, outcomes = inputs
    predictions = draws.mean(axis=1, keepdims=True)  # (b, 1, n)
    assert score(predictions, outcomes) == pytest.approx([expected])


SCORES = [
    pytest.param(prediction.rmse, id='rmse'),
    pytest.param(prediction.r2, id='r2'),
    pytest.param(prediction.brier, id='brier'),
    pytest.param(prediction.auc, id='auc'),
]


def _simulate_binary() -> tuple[np.ndarray, np.ndarray]:
    """Draws of predicted probabilities for 20 binary outcomes in each of 2 datasets, which serve
    all four metrics.
    """
    rng = np.random.default_rng(0)
    draws = rng.uniform(size=(2, 100, 20))  # (b, s, n)
    outcomes = rng.binomial(1, 0.5, size=(2, 20)).astype(float)  # (b, n)
    return draws, outcomes


@pytest.fixture
def predictions() -> tuple[np.ndarray, np.ndarray]:
    """The draws and outcomes that the fixtures `absent` and `spoiled` read."""
    return _simulate_binary()


@pytest.mark.parametrize('score', SCORES)
def test_weights_scaled_by_a_constant_give_the_same_scores(score) -> None:
    draws, outcomes = _simulate_binary()
    weights = np.random.default_rng(1).uniform(size=(2, 100))  # (b, s)
    np.testing.assert_allclose(
        score(draws, outcomes, weights), score(draws, outcomes, 10 * weights)
    )


UNDEFINED_SCORES = [
    pytest.param(
        prediction.auc,
        BINARY[0],
        np.zeros((1, 4)),
        id='auc of a dataset with only 0s, which leaves no pair of 1 and 0',
    ),
    pytest.param(
        prediction.r2,
        CONTINUOUS[0][..., :1],
        CONTINUOUS[1][:, :1],
        id='r2 of a dataset of one outcome, which leaves no variance to explain',
    ),
]


@pytest.mark.parametrize(('score', 'draws', 'outcomes'), UNDEFINED_SCORES)
def test_an_undefined_score_is_nan_with_scikit_learns_warning(
    score, draws: np.ndarray, outcomes: np.ndarray
) -> None:
    """The warning says why the score is NaN, since a NaN score otherwise marks a dataset without
    a present outcome.
    """
    with pytest.warns(UndefinedMetricWarning):
        scores = score(draws, outcomes)
    assert np.isnan(scores[0])


@pytest.mark.parametrize('score', [prediction.brier, prediction.auc], ids=['brier', 'auc'])
@pytest.mark.parametrize(
    'value',
    [
        pytest.param(0.5, id='a proportion'),
        pytest.param(2.0, id='a count, which scikit-learn takes as a class'),
        pytest.param(-1.0, id='a label of -1 for a 0'),
    ],
)
def test_an_outcome_other_than_0_or_1_raises_in_the_binary_scores(score, value: float) -> None:
    """A wrong coding of a binary outcome yields no score."""
    draws, outcomes = BINARY
    miscoded = outcomes.copy()
    miscoded[0, 2] = value
    with pytest.raises(ValueError, match='an outcome is neither 0 nor 1'):
        score(draws, miscoded)


def test_an_absent_outcome_gets_a_nan_brier_score(absent: tuple[np.ndarray, np.ndarray]) -> None:
    padded_draws, padded_outcomes = absent
    scores = prediction.brier(padded_draws, padded_outcomes, pointwise=True)  # (b, n)
    assert np.isnan(scores[0, 3])


@pytest.mark.parametrize('score', SCORES)
def test_an_absent_outcome_leaves_its_dataset_score_unchanged(
    score,
    predictions: tuple[np.ndarray, np.ndarray],
    absent: tuple[np.ndarray, np.ndarray],
) -> None:
    draws, outcomes = predictions
    padded_draws, padded_outcomes = absent
    kept_draws = np.delete(draws, 3, axis=2)  # (b, s, n - 1)
    kept_outcomes = np.delete(outcomes, 3, axis=1)  # (b, n - 1)
    np.testing.assert_allclose(
        score(padded_draws, padded_outcomes)[0], score(kept_draws, kept_outcomes)[0]
    )


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('score', SCORES)
def test_a_dataset_without_a_present_outcome_scores_nan_without_a_warning(score) -> None:
    """It drops out of a summary over datasets, as a NaN score of an absent outcome does."""
    draws, outcomes = _simulate_binary()
    draws[1] = np.nan
    outcomes[1] = np.nan
    scores = score(draws, outcomes)
    assert np.isnan(scores[1])
    assert np.isfinite(scores[0])


@pytest.mark.parametrize('score', SCORES)
def test_an_invalid_draw_outcome_or_weight_raises(
    score, spoiled: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str]
) -> None:
    """A failed sampler or a broken pipeline yields no score."""
    inputs, message = spoiled
    with pytest.raises(ValueError, match=message):
        score(*inputs)


@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
def test_the_scores_return_their_stored_numbers(suffix: str) -> None:
    """Release 0.3.0 scored the stored replications and probabilities once (fixtures/stored.py),
    so a change of its numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    continuous = stored['replications'], stored['outcomes']
    binary = stored['probabilities'], stored['binary_outcomes']
    weights = stored['predictive_weights'] if suffix else None
    scores = {
        'rmse': prediction.rmse(*continuous, weights),
        'r2': prediction.r2(*continuous, weights),
        'brier': prediction.brier(*binary, weights),
        'auc': prediction.auc(*binary, weights),
    }
    for name, score in scores.items():
        expected = stored[f'prediction_{name}{suffix}']
        np.testing.assert_allclose(score, expected, rtol=1e-12, err_msg=name)
