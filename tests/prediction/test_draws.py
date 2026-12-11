"""The draws module's seams: the CRPS, the PIT, coverage and the predictive p-value, each on the
predictive draws of b datasets.
"""

from __future__ import annotations

import numpy as np
import pytest
from arviz_stats.base import array_stats
from scipy.stats import kstest

from bayesvet import prediction, utils

# three draws of one outcome, which is 2
DRAWS = np.array([[[0.0], [1.0], [3.0]]])  # (b, s, n)
OUTCOMES = np.array([[2.0]])  # (b, n)
WEIGHTS = np.array([[1.0, 2.0, 1.0]])  # (b, s)

HAND_CRPS = [
    pytest.param(None, 2 / 3, id='unweighted: 4/3 - (1 + 3 + 2)/9'),
    pytest.param(WEIGHTS, 0.6875, id='weighted: 5/4 - (2 + 3 + 4)/16'),
]


@pytest.mark.parametrize(('weights', 'expected'), HAND_CRPS)
def test_the_crps_of_three_draws_matches_its_value_worked_by_hand(
    weights: np.ndarray | None, expected: float
) -> None:
    """The CRPS is E|X - y| - E|X - X'|/2 of the weighted draws, whose second term sums
    w_i w_j |x_i - x_j| over the pairs of draws.
    """
    assert prediction.crps(DRAWS, OUTCOMES, weights) == pytest.approx([expected])


def test_the_crps_of_one_draw_is_the_absolute_error() -> None:
    """A point prediction enters as one draw and scores on the outcome's scale."""
    predictions = np.array([[[0.5, 2.0, -1.0]]])  # (b, s, n)
    outcomes = np.array([[1.0, 2.0, 1.0]])  # (b, n)
    scores = prediction.crps(predictions, outcomes, pointwise=True)
    assert scores == pytest.approx(np.array([[0.5, 0.0, 2.0]]))


HAND_PITS = [
    pytest.param(None, 2 / 3, id='unweighted: 2 of 3 draws below'),
    pytest.param(WEIGHTS, 0.75, id='weighted: 1/4 + 2/4 below'),
]


@pytest.mark.parametrize(('weights', 'expected'), HAND_PITS)
def test_the_pit_on_draws_without_ties_is_the_weighted_share_below(
    weights: np.ndarray | None, expected: float
) -> None:
    pits = prediction.pit(DRAWS, OUTCOMES, np.random.default_rng(0), weights)
    assert pits == pytest.approx(np.array([[expected]]))


def test_the_pits_of_a_calibrated_discrete_prediction_are_near_uniform() -> None:
    """A Poisson outcome ties with many of its draws. At one rate, ties counted half would bunch
    its PITs at the middle of each count, which the test rejects, and ties broken at random leave
    them uniform (Czado et al., 2009).
    """
    rng = np.random.default_rng(0)
    outcomes = rng.poisson(3.0, size=(2, 500)).astype(float)  # (b, n)
    draws = rng.poisson(3.0, size=(2, 1000, 500)).astype(float)  # (b, s, n)
    pits = prediction.pit(draws, outcomes, rng)  # (b, n)
    assert kstest(pits.ravel(), 'uniform').pvalue > 0.05


def test_one_seed_gives_one_pit() -> None:
    """The caller's generator breaks the ties, so a seed reproduces the PITs of discrete draws."""
    rng = np.random.default_rng(0)
    outcomes = rng.poisson(3.0, size=(2, 50)).astype(float)  # (b, n)
    draws = rng.poisson(3.0, size=(2, 100, 50)).astype(float)  # (b, s, n)
    first = prediction.pit(draws, outcomes, np.random.default_rng(1))
    second = prediction.pit(draws, outcomes, np.random.default_rng(1))
    np.testing.assert_array_equal(first, second)


def _share_inside(draws: np.ndarray, outcomes: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """The share of each dataset's outcomes inside the draws' central intervals, whose ends are
    the draws' inverted-CDF quantiles at (1 - level)/2 and (1 + level)/2.
    """
    starts = np.quantile(draws, (1 - levels) / 2, axis=1, method='inverted_cdf')  # (l, b, n)
    ends = np.quantile(draws, (1 + levels) / 2, axis=1, method='inverted_cdf')  # (l, b, n)
    inside = (starts <= outcomes) & (outcomes <= ends)  # (l, b, n)
    return inside.mean(axis=2).T  # (b, l)


def test_coverage_is_the_share_of_outcomes_inside_the_central_intervals() -> None:
    """At 99 draws no interval's end falls on a PIT of k/99, so both read the same draws as
    the interval's ends. The outcomes spread wider than the draws, so coverage falls short.
    """
    rng = np.random.default_rng(0)
    outcomes = rng.normal(0.0, 1.5, size=(2, 200))  # (b, n)
    draws = rng.normal(0.0, 1.0, size=(2, 99, 200))  # (b, s, n)
    levels = np.array([0.5, 0.8, 0.9])  # (l,)
    pits = prediction.pit(draws, outcomes, rng)  # (b, n)
    expected = _share_inside(draws, outcomes, levels)  # (b, l)
    np.testing.assert_allclose(prediction.coverage(pits, levels), expected)


def test_too_narrow_intervals_give_a_negative_coverage_error_and_too_wide_a_positive_one() -> None:
    """Dataset 0 predicts with half the outcomes' SD and dataset 1 with twice it. Every level errs
    in its dataset's direction, so no error cancels and the absolute error is the signed one's
    size.
    """
    rng = np.random.default_rng(0)
    outcomes = rng.normal(0.0, 1.0, size=(2, 200))  # (b, n)
    scales = np.array([0.5, 2.0])[:, None, None]  # (b, 1, 1)
    draws = rng.normal(0.0, scales, size=(2, 1000, 200))  # (b, s, n)
    pits = prediction.pit(draws, outcomes, rng)  # (b, n)
    errors = prediction.coverage_error(pits)  # (b,)
    assert errors[0] < 0 < errors[1]
    assert prediction.absolute_coverage_error(pits) == pytest.approx(np.abs(errors))


# four draws of one statistic, whose observed value 3 ties with draw 2
STATISTICS = np.array([[[1.0], [2.0], [3.0], [4.0]]])  # (b, s, t)
OBSERVED = np.array([[3.0]])  # (b, t)

HAND_P_VALUES = [
    pytest.param(None, 0.375, id='unweighted: 1/4 above + 1/4 tied/2'),
    pytest.param(np.array([[1.0, 1.0, 2.0, 4.0]]), 0.625, id='weighted: 4/8 above + 2/8 tied/2'),
]


@pytest.mark.parametrize(('weights', 'expected'), HAND_P_VALUES)
def test_the_predictive_p_value_with_a_tie_matches_its_value_worked_by_hand(
    weights: np.ndarray | None, expected: float
) -> None:
    p_values = prediction.predictive_p_value(STATISTICS, OBSERVED, weights)
    assert p_values == pytest.approx(np.array([[expected]]))


def _simulate_gaussian() -> tuple[np.ndarray, np.ndarray]:
    """Calibrated draws of 20 outcomes of N(0, 1) in each of 2 datasets."""
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(2, 100, 20))  # (b, s, n)
    outcomes = rng.normal(size=(2, 20))  # (b, n)
    return draws, outcomes


def _pad(draws: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marks outcome 3 of dataset 0 absent, as a padded row whose draws are NaN as well."""
    padded_draws = draws.copy()
    padded_outcomes = outcomes.copy()
    padded_draws[0, :, 3] = np.nan
    padded_outcomes[0, 3] = np.nan
    return padded_draws, padded_outcomes


def _pits(draws: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return prediction.pit(draws, outcomes, np.random.default_rng(0))  # (b, n)


def _coverage(draws: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return prediction.coverage(_pits(draws, outcomes), np.array([0.5, 0.9]))  # (b, l)


def _coverage_error(draws: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return prediction.coverage_error(_pits(draws, outcomes))  # (b,)


def _absolute_coverage_error(draws: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return prediction.absolute_coverage_error(_pits(draws, outcomes))  # (b,)


DATASET_SCORES = [
    pytest.param(prediction.crps, id='crps'),
    pytest.param(_coverage, id='coverage'),
    pytest.param(_coverage_error, id='coverage error'),
    pytest.param(_absolute_coverage_error, id='absolute coverage error'),
]


def test_an_absent_outcome_gets_a_nan_pit_and_a_nan_crps() -> None:
    padded_draws, padded_outcomes = _pad(*_simulate_gaussian())
    pits = _pits(padded_draws, padded_outcomes)  # (b, n)
    scores = prediction.crps(padded_draws, padded_outcomes, pointwise=True)  # (b, n)
    assert np.isnan(pits[0, 3])
    assert np.isnan(scores[0, 3])


@pytest.mark.parametrize('score', DATASET_SCORES)
def test_an_absent_outcome_leaves_its_dataset_score_unchanged(score) -> None:
    """The draws hold no ties, so the generator breaks none and the PITs stay the same."""
    draws, outcomes = _simulate_gaussian()
    padded_draws, padded_outcomes = _pad(draws, outcomes)
    kept_draws = np.delete(draws, 3, axis=2)  # (b, s, n - 1)
    kept_outcomes = np.delete(outcomes, 3, axis=1)  # (b, n - 1)
    np.testing.assert_allclose(
        score(padded_draws, padded_outcomes)[0], score(kept_draws, kept_outcomes)[0]
    )


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('score', DATASET_SCORES)
def test_a_dataset_without_a_present_outcome_scores_nan_without_a_warning(score) -> None:
    """It drops out of a summary over datasets, as a NaN score of an absent outcome does."""
    draws, outcomes = _simulate_gaussian()
    draws[1] = np.nan
    outcomes[1] = np.nan
    scores = score(draws, outcomes)
    assert np.all(np.isnan(scores[1]))
    assert np.all(np.isfinite(scores[0]))


def test_an_absent_observed_value_gets_a_nan_p_value() -> None:
    observed = np.array([[np.nan]])  # (b, t)
    assert np.isnan(prediction.predictive_p_value(STATISTICS, observed)[0, 0])


def _pit(draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return prediction.pit(draws, outcomes, np.random.default_rng(0), weights)  # (b, n)


WEIGHTED_SCORES = [
    pytest.param(prediction.crps, id='crps'),
    pytest.param(_pit, id='pit'),
    pytest.param(prediction.predictive_p_value, id='p-value'),
]


@pytest.mark.parametrize('score', WEIGHTED_SCORES)
@pytest.mark.parametrize(
    'where, value, message',
    [
        pytest.param(
            'draws', np.nan, 'outcome is not finite', id='a NaN draw of a present outcome'
        ),
        pytest.param(
            'draws', np.inf, 'outcome is not finite', id='an infinite draw of a present outcome'
        ),
        pytest.param('outcomes', np.inf, 'outcome is infinite', id='an infinite outcome'),
        pytest.param('weights', np.nan, 'a weight', id='a NaN weight'),
        pytest.param('weights', np.inf, 'a weight', id='an infinite weight'),
        pytest.param('weights', -0.1, 'a weight', id='a negative weight'),
    ],
)
def test_an_invalid_draw_outcome_or_weight_raises(score, where, value, message) -> None:
    """A failed sampler or a broken pipeline yields no score."""
    draws, outcomes = _simulate_gaussian()
    weights = np.ones((2, 100))  # (b, s)
    inputs = {'draws': draws, 'outcomes': outcomes, 'weights': weights}
    inputs[where][0, 0, ...] = value
    with pytest.raises(ValueError, match=message):
        score(draws, outcomes, weights)


# =====================================================================================
# the PIT on chunks of outcomes
# =====================================================================================

ZERO_WEIGHTS = np.random.default_rng(1).uniform(0.5, 1.5, size=(2, 100))  # (b, s)
ZERO_WEIGHTS[:, :10] = 0.0


def _simulate_counts() -> tuple[np.ndarray, np.ndarray]:
    """Poisson draws of 20 outcomes in each of 2 datasets, which tie with their outcome."""
    rng = np.random.default_rng(0)
    draws = rng.poisson(3.0, size=(2, 100, 20)).astype(float)  # (b, s, n)
    outcomes = rng.poisson(3.0, size=(2, 20)).astype(float)  # (b, n)
    return draws, outcomes


def _pit_by_arviz_stats(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """The PIT of each outcome by arviz-stats' `loo_pit`, which holds several arrays of the
    input's size.
    """
    rows = np.moveaxis(draws, 1, -1)  # (b, n, s)
    log_weights = np.zeros(draws.shape[:-1])  # (b, s)
    if weights is not None:
        with np.errstate(divide='ignore'):
            log_weights = np.log(weights / weights.sum(axis=1, keepdims=True))  # (b, s)
    log_weights = np.broadcast_to(log_weights[:, None, :], rows.shape)  # (b, n, s)
    return array_stats.loo_pit(
        rows, outcomes, log_weights, chain_axis=None, draw_axis=-1, random_state=_rng()
    )  # (b, n)


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.mark.parametrize(
    'simulate, weights',
    [
        pytest.param(_simulate_gaussian, None, id='continuous draws'),
        pytest.param(_simulate_gaussian, ZERO_WEIGHTS, id='weighted draws, 10 of weight 0'),
        pytest.param(_simulate_counts, None, id='counts: ties broken by the generator'),
        pytest.param(_simulate_counts, ZERO_WEIGHTS, id='weighted counts'),
    ],
)
def test_pit_matches_the_pit_of_arviz_stats_up_to_rounding(
    simulate, weights: np.ndarray | None
) -> None:
    """`pit` takes the sums of arviz-stats' `loo_pit` on chunks of outcomes, and it draws the
    uniforms that break ties as arviz-stats draws them, so one seed gives the same PITs.
    """
    draws, outcomes = simulate()
    expected = _pit_by_arviz_stats(draws, outcomes, weights)  # (b, n)
    pits = prediction.pit(draws, outcomes, _rng(), weights)  # (b, n)
    np.testing.assert_allclose(pits, expected, rtol=1e-10, atol=1e-12)


def test_chunks_of_outcomes_give_the_pits_of_one_chunk(monkeypatch) -> None:
    """Chunks of 3 of a dataset's 20 outcomes give each outcome the PIT it gets when all 20 run
    as one chunk.
    """
    draws, outcomes = _simulate_counts()
    whole = prediction.pit(draws, outcomes, _rng(), ZERO_WEIGHTS)  # (b, n)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 300)
    chunked = prediction.pit(draws, outcomes, _rng(), ZERO_WEIGHTS)  # (b, n)
    np.testing.assert_array_equal(chunked, whole)
