"""The likelihood module's seams: the NLL, the LPD and PSIS-LOO, each on the pointwise
log-likelihood of b datasets, and the log-sum-exp they share.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from arviz_stats.base import array_stats
from scipy.special import logsumexp
from scipy.stats import norm

from bayesvet import prediction, utils
from bayesvet.prediction import likelihood

FIXTURES = Path(__file__).parent.parent / 'fixtures'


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


# =====================================================================================
# the log predictive
# =====================================================================================


# draw 0 gives outcomes 0 and 1 the densities 0.2 and 0.6, draw 1 gives them 0.4 and 0.2
DENSITIES = np.array([[[0.2, 0.6], [0.4, 0.2]]])  # (b, s, n)


HAND_PRODUCTS = [
    pytest.param(None, 0.12, id='unweighted: 0.3 · 0.4'),
    pytest.param(np.array([[1.0, 3.0]]), 0.105, id='weighted: 0.35 · 0.3'),
]


@pytest.mark.parametrize(('weights', 'product'), HAND_PRODUCTS)
def test_nll_and_lpd_of_two_draws_match_their_values_worked_by_hand(
    weights: np.ndarray | None, product: float
) -> None:
    """The product of the outcomes' mean densities gives the NLL -(log product)/2 and the LPD
    log product. Weights 1 and 3 enter normalized, as 0.25 and 0.75.
    """
    log_likelihood = np.log(DENSITIES)
    assert prediction.nll(log_likelihood, weights) == pytest.approx([-np.log(product) / 2])
    assert prediction.lpd(log_likelihood, weights) == pytest.approx([np.log(product)])


def test_a_log_likelihood_of_minus_inf_scores_as_a_density_of_0_in_nll_and_lpd() -> None:
    """Draw 0 gives outcome 0 the density 0, so the mean densities are 0.2 and 0.4."""
    log_likelihood = np.log(DENSITIES)
    log_likelihood[0, 0, 0] = -np.inf
    assert prediction.nll(log_likelihood) == pytest.approx([-np.log(0.08) / 2])
    assert prediction.lpd(log_likelihood) == pytest.approx([np.log(0.08)])


# =====================================================================================
# leave-one-out
# =====================================================================================


def test_the_loo_elpd_of_a_conjugate_gaussian_model_lies_near_its_exact_value() -> None:
    log_likelihood, exact = _simulate_gaussian(draws=4_000)
    scores = prediction.loo(log_likelihood, pointwise=True)
    np.testing.assert_allclose(scores.elpd, exact, atol=0.05)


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


def test_fewer_than_30_draws_raise_in_loo() -> None:
    """The Pareto fit reads the largest ⌊s/5⌋ ratios, and below 30 draws their first quartile
    is their minimum, which leaves no outcome a finite k̂.
    """
    log_likelihood, _ = _simulate_gaussian(draws=30)
    assert np.all(np.isfinite(prediction.loo(log_likelihood).khat))
    with pytest.raises(ValueError, match='30 draws'):
        prediction.loo(log_likelihood[:, :29])


def test_a_khat_that_psis_cannot_fit_is_inf() -> None:
    """With 90 of 100 weights 0, half the tail of 20 ratios is 0, which the Pareto fit cannot fit,
    and a NaN k̂ would read as an absent outcome.
    """
    log_likelihood, _ = _simulate_gaussian(draws=100)
    weights = np.zeros((2, 100))  # (b, s)
    weights[:, :10] = 1.0
    assert np.all(prediction.loo(log_likelihood, weights).khat == np.inf)


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    'draws, dataset, outcome',
    [
        pytest.param(100, 0, 3, id='one outcome'),
        pytest.param(1_112, 0, 3, id='one outcome at 1,112 draws: a Pareto grid that holds b = 0'),
        pytest.param(
            100, slice(None), slice(None), id='every outcome: a chunk that leaves the fit no row'
        ),
    ],
)
def test_a_log_likelihood_equal_in_every_draw_scores_exactly_with_an_inf_khat_and_no_warning(
    draws: int, dataset: int | slice, outcome: int | slice
) -> None:
    """Its importance ratios are all equal, a tail the Pareto fit cannot fit, so they stay raw and
    give the outcome its exact log density. arviz-stats raises on such a tail, which made the whole
    call raise.
    """
    log_likelihood, _ = _simulate_gaussian(draws)
    log_likelihood[dataset, :, outcome] = -1.5
    scores = prediction.loo(log_likelihood, pointwise=True)
    np.testing.assert_allclose(scores.elpd[dataset, outcome], -1.5)
    assert np.all(scores.khat[dataset, outcome] == np.inf)


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    'span',
    [
        pytest.param(943.1, id='a subnormal quartile the grid still holds'),
        pytest.param(985.0, id='a subnormal quartile that overflows the grid'),
        pytest.param(1000.0, id='a quartile of 0'),
    ],
)
def test_a_tail_whose_quartile_underflows_gets_an_inf_khat_and_no_warning(span: float) -> None:
    """One draw holds all the weight, so the tail of 189 ratios spans `span` nats and its first
    quartile exceeds the cutoff by about exp(-0.75 · span). A subnormal exceedance carries too few
    digits for the Pareto fit, and its grid overflows. MetaBeta's Laplace posteriors met this case.
    """
    row = np.concatenate([np.full(3_810, 2_000.0), np.linspace(span, 0.0, 190)])  # (s,)
    log_likelihood = row[None, :, None]  # (b, s, n)
    assert prediction.loo(log_likelihood).khat[0, 0] == np.inf


WEIGHTS = np.random.default_rng(1).uniform(0.5, 1.5, size=(2, 1_000))  # (b, s)


def _score_by_arviz_stats(
    log_likelihood: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """The pointwise ELPD and k̂ of arviz-stats' PSIS-LOO, which loops over the outcomes."""
    rows = np.moveaxis(log_likelihood, 1, -1)  # (b, n, s)
    if weights is None:
        elpd, khat, _ = array_stats.loo(rows, chain_axis=None, draw_axis=-1)  # (b, n)
        return elpd, khat
    log_weights = np.log(weights / weights.sum(axis=1, keepdims=True))  # (b, s)
    log_targets = np.broadcast_to(log_weights[:, None, :], rows.shape)  # (b, n, s)
    elpd, khat, _ = array_stats.loo_approximate_posterior(
        rows, log_targets, np.zeros(rows.shape), chain_axis=None, draw_axis=-1
    )  # (b, n)
    return elpd, khat


@pytest.mark.parametrize(
    'draws, factor, weights',
    [
        pytest.param(1_000, 1.0, None, id='exact draws'),
        pytest.param(100, 1.0, None, id='100 draws: a tail of s/5 draws'),
        pytest.param(1_000, 5.0, None, id='a sharper likelihood: k̂ above 0.7 for some outcomes'),
        pytest.param(1_000, 1.0, WEIGHTS, id='weighted draws'),
    ],
)
def test_loo_matches_the_psis_of_arviz_stats_up_to_rounding(
    draws: int, factor: float, weights: np.ndarray | None
) -> None:
    """`loo` runs a PSIS of its own, which follows the steps of arviz-stats' loop over the
    outcomes on chunks of outcomes.
    """
    log_likelihood, _ = _simulate_gaussian(draws)
    log_likelihood = factor * log_likelihood
    elpd, khat = _score_by_arviz_stats(log_likelihood, weights)
    scores = prediction.loo(log_likelihood, weights, pointwise=True)
    np.testing.assert_allclose(scores.elpd, elpd, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scores.khat, khat, rtol=1e-10, atol=1e-12)


def test_chunks_of_outcomes_give_the_scores_of_one_chunk(monkeypatch) -> None:
    """Chunks of 3 of the 40 outcomes, one of which spans both datasets, give each outcome the
    scores it gets when all 40 run as one chunk.
    """
    log_likelihood, _ = _simulate_gaussian(draws=1_000)
    whole = prediction.loo(log_likelihood, WEIGHTS, pointwise=True)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 3_000)
    chunked = prediction.loo(log_likelihood, WEIGHTS, pointwise=True)
    np.testing.assert_array_equal(chunked.elpd, whole.elpd)
    np.testing.assert_array_equal(chunked.khat, whole.khat)


# =====================================================================================
# every score
# =====================================================================================


def _loo_elpd(
    log_likelihood: np.ndarray, weights: np.ndarray | None = None, pointwise: bool = False
) -> np.ndarray:
    return prediction.loo(log_likelihood, weights, pointwise).elpd


SCORES = [
    pytest.param(prediction.nll, id='nll'),
    pytest.param(prediction.lpd, id='lpd'),
    pytest.param(_loo_elpd, id='loo'),
]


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


@pytest.mark.parametrize('score', SCORES)
def test_a_log_likelihood_of_minus_inf_in_a_draw_of_weight_0_leaves_the_scores_unchanged(
    score,
) -> None:
    """A weight of 0 drops its draw, whatever its log-likelihood."""
    log_likelihood, _ = _simulate_gaussian(draws=100)
    spoiled = log_likelihood.copy()
    spoiled[0, 5, 3] = -np.inf
    weights = np.ones((2, 100))  # (b, s)
    weights[0, 5] = 0.0
    np.testing.assert_array_equal(
        score(spoiled, weights, pointwise=True), score(log_likelihood, weights, pointwise=True)
    )


# =====================================================================================
# the log-sum-exp
# =====================================================================================


VALUES = np.random.default_rng(0).normal(-3.0, 2.0, size=(2, 100, 20))  # (b, s, n)
ZERO_WEIGHTS = np.random.default_rng(1).uniform(0.5, 1.5, size=(2, 100))  # (b, s)
ZERO_WEIGHTS[:, :10] = 0.0


def _with(index: tuple, value: float) -> np.ndarray:
    changed = VALUES.copy()
    changed[index] = value
    return changed


@pytest.mark.parametrize(
    'values, weights',
    [
        pytest.param(VALUES, None, id='unweighted'),
        pytest.param(VALUES, ZERO_WEIGHTS / ZERO_WEIGHTS.sum(axis=1, keepdims=True), id='weighted'),
        pytest.param(VALUES - 1_000, None, id='values whose exp underflows without a shift'),
        pytest.param(_with((0, slice(None), 3), -np.inf), None, id='a column of -inf'),
        pytest.param(_with((0, slice(None), 3), np.nan), None, id='a column of NaN'),
        pytest.param(
            _with((0, 5, 3), 1_000.0), ZERO_WEIGHTS, id='a draw of weight 0 that overflows'
        ),
        pytest.param(_with((0, 5, 3), -np.inf), ZERO_WEIGHTS, id='a draw of weight 0 at -inf'),
        pytest.param(VALUES[0], None, id='values without leading axes'),
    ],
)
def test_log_sum_exp_matches_scipy_up_to_rounding(
    values: np.ndarray, weights: np.ndarray | None
) -> None:
    """`_log_sum_exp` follows PyTorch's steps, where scipy's takes more passes for precision."""
    scipy_weights = None if weights is None else weights[..., None]  # (..., s, 1)
    with np.errstate(divide='ignore'):
        expected = logsumexp(values, axis=-2, b=scipy_weights)  # (..., n)
    sums = likelihood._log_sum_exp(values, weights)  # (..., n)
    np.testing.assert_allclose(sums, expected, rtol=1e-10, atol=1e-12)


def test_chunks_of_columns_give_the_log_sum_exp_of_one_chunk(monkeypatch) -> None:
    """Chunks of 3 of the 20 columns give each column the sum it gets as one chunk."""
    whole = likelihood._log_sum_exp(VALUES, ZERO_WEIGHTS)  # (b, n)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 300)
    chunked = likelihood._log_sum_exp(VALUES, ZERO_WEIGHTS)  # (b, n)
    np.testing.assert_array_equal(chunked, whole)


# =====================================================================================
# stored numbers
# =====================================================================================


@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
def test_the_scores_return_their_stored_numbers(suffix: str) -> None:
    """Release 0.3.0 scored the stored log-likelihood once (fixtures/stored.py), so a change of its
    numbers fails before a minor release. Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    log_likelihood = stored['log_likelihood']
    weights = stored['predictive_weights'] if suffix else None
    left_out = prediction.loo(log_likelihood, weights)
    scores = {
        'nll': prediction.nll(log_likelihood, weights),
        'lpd': prediction.lpd(log_likelihood, weights),
        'loo_nll': left_out.nll,
        'loo_elpd': left_out.elpd,
        'loo_khat': left_out.khat,
    }
    for name, score in scores.items():
        expected = stored[f'prediction_{name}{suffix}']
        np.testing.assert_allclose(score, expected, rtol=1e-12, err_msg=name)
