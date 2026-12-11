"""The likelihood module's seams: the NLL, the ELPD and PSIS-LOO, each on the pointwise
log-likelihood of b datasets.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from bayesvet import prediction

# draw 0 gives outcomes 0 and 1 the densities 0.2 and 0.6, draw 1 gives them 0.4 and 0.2
DENSITIES = np.array([[[0.2, 0.6], [0.4, 0.2]]])  # (b, s, n)


def _simulate_gaussian(draws: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The log-likelihood of exact posterior draws of a normal mean μ, under the prior N(0, 2²),
    from 20 outcomes of N(μ, 1) in each of 2 datasets, and its exact leave-one-out log density.
    Leaving out outcome i gives the posterior N(m_i, v_i) and the predictive N(m_i, 1 + v_i).
    """
    rng = np.random.default_rng(seed)
    outcomes = rng.normal(1.0, 1.0, size=(2, 20))  # (b, n)
    variance = 1 / (1 / 4 + 20)
    mean = variance * outcomes.sum(axis=1)  # (b,)
    mu = rng.normal(mean[:, None], np.sqrt(variance), size=(2, draws))  # (b, s)
    log_likelihood = norm.logpdf(outcomes[:, None, :], loc=mu[:, :, None])  # (b, s, n)
    loo_variance = 1 / (1 / 4 + 19)
    loo_means = loo_variance * (outcomes.sum(axis=1, keepdims=True) - outcomes)  # (b, n)
    exact = norm.logpdf(outcomes, loc=loo_means, scale=np.sqrt(1 + loo_variance))  # (b, n)
    return log_likelihood, exact


def _loo_elpd(
    log_likelihood: np.ndarray, weights: np.ndarray | None = None, pointwise: bool = False
) -> np.ndarray:
    return prediction.loo(log_likelihood, weights, pointwise).elpd


SCORES = [
    pytest.param(prediction.nll, id='nll'),
    pytest.param(prediction.elpd, id='elpd'),
    pytest.param(_loo_elpd, id='loo'),
]


def test_nll_and_elpd_of_two_draws_match_their_values_worked_by_hand() -> None:
    """The mean densities 0.3 and 0.4 give the NLL -(log 0.3 + log 0.4)/2 and the ELPD log 0.12."""
    log_likelihood = np.log(DENSITIES)
    assert prediction.nll(log_likelihood) == pytest.approx([-np.log(0.12) / 2])
    assert prediction.elpd(log_likelihood) == pytest.approx([np.log(0.12)])


def test_weighted_nll_and_elpd_of_two_draws_match_their_values_worked_by_hand() -> None:
    """Weights 1 and 3, normalized to 0.25 and 0.75, give the mean densities 0.35 and 0.3,
    whose product is 0.105.
    """
    log_likelihood = np.log(DENSITIES)
    weights = np.array([[1.0, 3.0]])  # (b, s)
    assert prediction.nll(log_likelihood, weights) == pytest.approx([-np.log(0.105) / 2])
    assert prediction.elpd(log_likelihood, weights) == pytest.approx([np.log(0.105)])


def test_the_loo_elpd_of_a_conjugate_gaussian_model_lies_near_its_exact_value() -> None:
    log_likelihood, exact = _simulate_gaussian(draws=4_000)
    scores = prediction.loo(log_likelihood, pointwise=True)
    np.testing.assert_allclose(scores.elpd, exact, atol=0.05)


@pytest.mark.parametrize('score', SCORES)
def test_weights_scaled_by_a_constant_give_the_same_scores(score) -> None:
    log_likelihood, _ = _simulate_gaussian(draws=100)
    weights = np.random.default_rng(1).random((2, 100))  # (b, s)
    np.testing.assert_allclose(score(log_likelihood, 7 * weights), score(log_likelihood, weights))


@pytest.mark.parametrize('score', SCORES)
def test_equal_weights_give_the_unweighted_scores(score) -> None:
    log_likelihood, _ = _simulate_gaussian(draws=100)
    weights = np.full((2, 100), 0.3)  # (b, s)
    np.testing.assert_allclose(score(log_likelihood, weights), score(log_likelihood))


@pytest.mark.parametrize('score', SCORES)
def test_an_absent_outcome_scores_nan_and_leaves_its_dataset_score_unchanged(score) -> None:
    """Outcome 3 of dataset 0 is a padded row, its log-likelihood NaN in every draw."""
    log_likelihood, _ = _simulate_gaussian(draws=100)
    padded = log_likelihood.copy()
    padded[0, :, 3] = np.nan
    kept = np.delete(log_likelihood, 3, axis=2)  # (b, s, n - 1)
    assert np.isnan(score(padded, pointwise=True)[0, 3])
    assert score(padded)[0] == pytest.approx(score(kept)[0])


@pytest.mark.parametrize('score', SCORES)
def test_a_dataset_without_a_present_outcome_scores_nan(score) -> None:
    """It drops out of a summary over datasets, as a NaN score of an absent outcome does."""
    log_likelihood, _ = _simulate_gaussian(draws=100)
    padded = log_likelihood.copy()
    padded[1] = np.nan
    scores = score(padded)  # (b,)
    assert np.isnan(scores[1])
    assert np.isfinite(scores[0])


@pytest.mark.parametrize('score', SCORES)
@pytest.mark.parametrize(
    'where, value, message',
    [
        pytest.param(
            'log_likelihood',
            np.nan,
            'NaN in only some draws',
            id='a NaN in one draw: a failed model',
        ),
        pytest.param('log_likelihood', np.inf, r'\+inf', id='a log-likelihood of +inf'),
        pytest.param('weights', np.nan, 'a weight', id='a NaN weight'),
        pytest.param('weights', np.inf, 'a weight', id='an infinite weight'),
        pytest.param('weights', -0.1, 'a weight', id='a negative weight'),
    ],
)
def test_an_invalid_log_likelihood_or_weight_raises(score, where, value, message) -> None:
    log_likelihood, _ = _simulate_gaussian(draws=100)
    weights = np.ones((2, 100))  # (b, s)
    inputs = {'log_likelihood': log_likelihood, 'weights': weights}
    inputs[where][0, 0, ...] = value
    with pytest.raises(ValueError, match=message):
        score(log_likelihood, weights)


def test_a_log_likelihood_of_minus_inf_scores_as_a_density_of_0_in_nll_and_elpd() -> None:
    """Draw 0 gives outcome 0 the density 0, so the mean densities are 0.2 and 0.4."""
    log_likelihood = np.log(DENSITIES)
    log_likelihood[0, 0, 0] = -np.inf
    assert prediction.nll(log_likelihood) == pytest.approx([-np.log(0.08) / 2])
    assert prediction.elpd(log_likelihood) == pytest.approx([np.log(0.08)])


@pytest.mark.parametrize(
    'weights',
    [
        pytest.param(None, id='unweighted'),
        pytest.param(np.ones((2, 100)), id='weighted'),
    ],
)
def test_a_log_likelihood_of_minus_inf_in_a_draw_of_positive_weight_raises_in_loo(
    weights: np.ndarray | None,
) -> None:
    """Its importance ratio 1/p(y_i | θ_s) is infinite, which PSIS cannot smooth."""
    log_likelihood, _ = _simulate_gaussian(draws=100)
    log_likelihood[0, 5, 3] = -np.inf
    with pytest.raises(ValueError, match='-inf'):
        prediction.loo(log_likelihood, weights)


@pytest.mark.parametrize('score', SCORES)
def test_a_log_likelihood_of_minus_inf_in_a_draw_of_weight_0_leaves_the_scores_finite(
    score,
) -> None:
    """A weight of 0 drops its draw, whatever its log-likelihood."""
    log_likelihood, _ = _simulate_gaussian(draws=100)
    log_likelihood[0, 5, 3] = -np.inf
    weights = np.ones((2, 100))  # (b, s)
    weights[0, 5] = 0.0
    assert np.all(np.isfinite(score(log_likelihood, weights, pointwise=True)))


def test_fewer_than_30_draws_raise_in_loo() -> None:
    """arviz-stats fits k̂ to the largest ⌊s/5⌋ ratios, and below 30 draws their first quartile
    is their minimum, which gives a NaN k̂.
    """
    log_likelihood, _ = _simulate_gaussian(draws=30)
    assert np.all(np.isfinite(prediction.loo(log_likelihood).khat))
    with pytest.raises(ValueError, match='30 draws'):
        prediction.loo(log_likelihood[:, :29])


def test_a_khat_that_psis_cannot_fit_is_inf() -> None:
    """With 90 of 100 weights 0, half the tail of 20 ratios is 0, so arviz-stats returns a NaN k̂,
    which would read as an absent outcome.
    """
    log_likelihood, _ = _simulate_gaussian(draws=100)
    weights = np.zeros((2, 100))  # (b, s)
    weights[:, :10] = 1.0
    assert np.all(prediction.loo(log_likelihood, weights).khat == np.inf)
