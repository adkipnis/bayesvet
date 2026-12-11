"""Whether `loo` scores weights that PSIS already smoothed as it scores the raw importance ratios.

An importance sampler hands in its weights either as the raw ratios p/q or smoothed by PSIS.
`loo` smooths their product with 1/p(y_i | θ_s), so smoothed weights are smoothed twice and raw
ratios once, as arviz-stats' `loo_approximate_posterior` smooths the log ratios log p - log q.
The checks run both on proposals of growing mismatch for a Bayesian linear regression with an
exact leave-one-out density, and pass if smoothing twice moves the ELPD little against the error
that smoothing once already carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from arviz_stats.base import array_stats
from scipy.stats import multivariate_normal, norm

from bayesvet import prediction

pytestmark = pytest.mark.slow

SEEDS = 50
PLANTED = -1  # the outcome of high leverage and a residual of 3 SDs


# =====================================================================================
# the regression
# =====================================================================================
# y ~ N(Xβ, 1) with the prior β ~ N(0, I), so the posterior N(m, V) and each outcome's
# leave-one-out predictive density are exact


@dataclass(frozen=True)
class _Regression:
    features: np.ndarray  # (n, d)
    outcomes: np.ndarray  # (n,)
    mean: np.ndarray  # (d,)
    covariance: np.ndarray  # (d, d)
    exact: np.ndarray  # (n,), each outcome's exact leave-one-out log density


@cache
def _simulate_regression() -> _Regression:
    """39 outcomes of an intercept and two slopes, plus one planted at x = (1, 3, 3)."""
    rng = np.random.default_rng(0)
    slopes = np.vstack([rng.standard_normal((39, 2)), [3.0, 3.0]])  # (n, 2)
    features = np.hstack([np.ones((40, 1)), slopes])  # (n, d)
    coefficients = rng.standard_normal(3)  # (d,)
    noise = np.append(rng.standard_normal(39), 3.0)  # (n,)
    outcomes = features @ coefficients + noise  # (n,)
    precision = np.eye(3) + features.T @ features  # (d, d)
    covariance = np.linalg.inv(precision)  # (d, d)
    mean = covariance @ features.T @ outcomes  # (d,)
    # leaving out outcome i removes x_i x_iᵀ from the precision and x_i y_i from Xᵀy
    loo_precisions = precision - np.einsum('nd,ne->nde', features, features)  # (n, d, d)
    loo_sums = features.T @ outcomes - features * outcomes[:, None]  # (n, d)
    loo_means = np.linalg.solve(loo_precisions, loo_sums[..., None])[..., 0]  # (n, d)
    spreads = np.linalg.solve(loo_precisions, features[..., None])[..., 0]  # (n, d)
    variances = 1 + np.einsum('nd,nd->n', features, spreads)  # (n,)
    centers = np.einsum('nd,nd->n', features, loo_means)  # (n,)
    exact = norm.logpdf(outcomes, loc=centers, scale=np.sqrt(variances))  # (n,)
    return _Regression(features, outcomes, mean, covariance, exact)


# =====================================================================================
# the arms
# =====================================================================================


@dataclass(frozen=True)
class _Arms:
    """The pointwise ELPDs and k̂s of `loo` on the same proposal draws, one row per seed.
    - once: the raw ratios p/q as weights, which `loo` smooths once
    - twice: the ratios smoothed by PSIS first, which `loo` smooths a second time
    """

    once: prediction.Loo
    twice: prediction.Loo
    khat_proposal: np.ndarray  # (r,), the k̂ of the first smoothing
    changed: np.ndarray  # (r,), whether the first smoothing changed the weights


@cache
def _run_arms(draws: int, scale: float, shift: float) -> _Arms:
    """Draws θ from the proposal N(m + shift · sd_1 · e_1, scale² V), whose ratio p/q has a
    Pareto tail of shape k = 1 - scale² for a scale below 1. Each check of a proposal reads the
    same run.
    """
    regression = _simulate_regression()
    log_ratios, log_likelihood = _draw_proposal(regression, draws, scale, shift)
    raw = np.exp(log_ratios - log_ratios.max(axis=1, keepdims=True))  # (r, s)
    # psislw smooths the log weights -ary
    log_smoothed, khat_proposal = array_stats.psislw(-log_ratios, axis=-1)  # (r, s), (r,)
    log_raw = log_ratios - np.log(raw.sum(axis=1, keepdims=True))  # (r, s)
    changed = np.abs(log_smoothed - log_raw).max(axis=1) > 1e-9  # (r,)
    once = prediction.loo(log_likelihood, raw, pointwise=True)
    twice = prediction.loo(log_likelihood, np.exp(log_smoothed), pointwise=True)
    return _Arms(once, twice, khat_proposal, changed)


def _draw_proposal(
    regression: _Regression, draws: int, scale: float, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    # one generator per count of draws, so every proposal reuses the same standard normals
    rng = np.random.default_rng(draws)
    normals = rng.standard_normal((SEEDS, draws, 3))  # (r, s, d)
    offset = np.zeros(3)  # (d,)
    offset[1] = shift * np.sqrt(regression.covariance[1, 1])
    center = regression.mean + offset  # (d,)
    root = np.linalg.cholesky(regression.covariance)  # (d, d)
    thetas = center + scale * normals @ root.T  # (r, s, d)
    log_posterior = multivariate_normal(regression.mean, regression.covariance).logpdf(thetas)
    log_proposal = multivariate_normal(center, scale**2 * regression.covariance).logpdf(thetas)
    log_ratios = log_posterior - log_proposal  # (r, s)
    predictions = thetas @ regression.features.T  # (r, s, n)
    log_likelihood = norm.logpdf(regression.outcomes, loc=predictions)  # (r, s, n)
    return log_ratios, log_likelihood


def _measure_rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


# =====================================================================================
# the checks
# =====================================================================================

# the proposals whose k = 1 - scale² lies below min(1 - 1/log10 s, 0.7) (Vehtari et al., 2024),
# fixed before the first run; a scale of 1.5 gives bounded ratios, the null case
GATED = [
    pytest.param(100, 1.5, 0.0, id='100 draws, a wide proposal: the null case'),
    pytest.param(100, 0.8, 0.0, id='100 draws, k = 0.36'),
    pytest.param(100, 0.8, 1.0, id='100 draws, k = 0.36 and shifted'),
    pytest.param(1_000, 1.5, 0.0, id='1000 draws, a wide proposal: the null case'),
    pytest.param(1_000, 0.8, 0.0, id='1000 draws, k = 0.36'),
    pytest.param(1_000, 0.8, 1.0, id='1000 draws, k = 0.36 and shifted'),
    pytest.param(1_000, 0.7, 0.0, id='1000 draws, k = 0.51'),
]


def test_raw_ratios_as_weights_give_loo_approximate_posterior_on_the_log_ratios() -> None:
    """Passing the raw ratios as weights smooths them once, so the arm `once` is the design
    that hands `loo` the log ratios.
    """
    regression = _simulate_regression()
    log_ratios, log_likelihood = _draw_proposal(regression, draws=100, scale=0.8, shift=1.0)
    raw = np.exp(log_ratios - log_ratios.max(axis=1, keepdims=True))  # (r, s)
    scores = prediction.loo(log_likelihood, raw, pointwise=True)
    log_targets = np.broadcast_to(log_ratios[:, :, None], log_likelihood.shape)  # (r, s, n)
    log_proposals = np.zeros_like(log_likelihood)  # (r, s, n)
    reference, _, _ = array_stats.loo_approximate_posterior(
        log_likelihood, log_targets, log_proposals, chain_axis=None, draw_axis=1
    )  # (r, n)
    np.testing.assert_allclose(scores.elpd, reference, atol=1e-10)


@pytest.mark.parametrize('draws, scale, shift', GATED)
def test_smoothing_twice_moves_the_elpd_little_against_the_error_of_smoothing_once(
    draws: int, scale: float, shift: float
) -> None:
    """The root mean square (RMS) of the change by smoothing twice stays below half the RMS error
    of smoothing once, for the total ELPD and for the planted outcome's. If the two were
    independent, smoothing twice would then add at most 12% to that error.
    """
    regression = _simulate_regression()
    arms = _run_arms(draws, scale, shift)
    changes = arms.twice.elpd - arms.once.elpd  # (r, n)
    errors = arms.once.elpd - regression.exact  # (r, n)
    assert _measure_rms(changes.sum(axis=1)) <= 0.5 * _measure_rms(errors.sum(axis=1))
    assert _measure_rms(changes[:, PLANTED]) <= 0.5 * _measure_rms(errors[:, PLANTED])


@pytest.mark.parametrize('draws, scale, shift', GATED)
def test_smoothing_twice_shifts_the_mean_elpd_by_less_than_its_spread_over_seeds(
    draws: int, scale: float, shift: float
) -> None:
    """The spec's check: the mean total ELPD of smoothing twice lies within one SD over seeds of
    the mean total ELPD of smoothing once.
    """
    arms = _run_arms(draws, scale, shift)
    once = arms.once.elpd.sum(axis=1)  # (r,)
    twice = arms.twice.elpd.sum(axis=1)  # (r,)
    assert abs(twice.mean() - once.mean()) <= once.std(ddof=1)


@pytest.mark.parametrize('draws, scale, shift', [case for case in GATED if case.values[1] < 1])
def test_the_first_smoothing_changes_the_weights_of_nearly_every_seed(
    draws: int, scale: float, shift: float
) -> None:
    """A k̂ that PSIS cannot fit leaves the weights raw, and smoothing twice would equal smoothing
    once, so the checks above would pass without testing anything.
    """
    arms = _run_arms(draws, scale, shift)
    assert arms.changed.mean() >= 0.9
