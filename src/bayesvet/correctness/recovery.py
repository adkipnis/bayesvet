"""recovery.py defines functions to check how close a method's posteriors lie to the ground truth.

Each recovery method is based on a point estimate from the posterior. We call the (posterior) error
the difference between the posterior mean m_i and the ground truth θ*_i of dataset i.
Each recovery method optionally takes weights from importance sampling.
For the posterior SD, we use ddof=1.

contents:
---------
bias          averages the signed errors
rmse          measures how far the posterior means lie from the ground truth
nrmse         normalizes the RMSE by the ground truth's SD for comparability over parameters
correlation   measures how faithfully the posterior means follow the ground truth
z_score       measures each posterior's error relative to its uncertainty
contraction   measures how much narrower each posterior is compared to its prior
"""

from __future__ import annotations

import numpy as np

from bayesvet.summaries import measure_mean, measure_moments
from bayesvet.utils import correlate, find_absent_in_targets, mask_absent

# =====================================================================================
# scores across datasets
# =====================================================================================


def bias(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The posterior error against the ground truth, averaged across datasets in the parameter's
    units.
    It is positive for a method that overestimates the ground truth and negative for one that
    underestimates it.
    Errors of opposite sign cancel.

    bias = 1/N Σ_i (m_i - θ*_i), with N the datasets that hold the parameter.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return _average_held(errors)  # (p,)


def rmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The squared posterior error, as a root mean across datasets.
    It is 0 for a method whose posterior means hit the ground truth.
    Unlike in the bias, errors of opposite sign do not cancel.

    RMSE = √(1/N Σ_i (m_i - θ*_i)²), with N the datasets that hold the parameter.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.sqrt(_average_held(errors**2))  # (p,)


def nrmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The RMSE in units of the ground truth's SD across datasets.
    It is 0 for a method whose posterior means hit the ground truth and about 1 for one that always
    guesses the ground truth's average.
    A parameter in fewer than 2 datasets gets a NaN NRMSE.

    NRMSE = RMSE/σ*, with σ* = √(1/(N - 1) Σ_i (θ*_i - θ̄*)²) the ground truth's SD, θ̄* its mean
    and N the datasets that hold the parameter.
    """
    root_mean_square = rmse(draws, ground_truth, weights)  # (p,)
    # the SD with ddof=1 needs 2 datasets, and numpy warns below that
    spread = _count_held(ground_truth) >= 2  # (p,)
    truth_sds = np.full(ground_truth.shape[1], np.nan)  # (p,)
    truth_sds[spread] = np.nanstd(ground_truth.compress(spread, axis=1), axis=0, ddof=1)
    return root_mean_square / truth_sds  # (p,)


def correlation(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """Pearson's r of the posterior means and the ground truth across datasets.
    It is 1 for a method whose posterior means order and space the datasets as the ground truth
    does (whatever their shift or scale) and near 0 for one whose posterior means are unrelated
    to it.
    A parameter in fewer than 2 datasets gets a NaN correlation.

    r = Σ_i (m_i - m̄)(θ*_i - θ̄*) / √(Σ_i (m_i - m̄)² Σ_i (θ*_i - θ̄*)²), with m̄ and θ̄* the means of
    the posterior means and of the ground truth.
    """
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = measure_mean(draws, weights, absent)  # (b, p)
    # an absent parameter's NaN ground truth drops its dataset
    return correlate(means, ground_truth)  # (p,)


# =====================================================================================
# scores per dataset
# =====================================================================================


def z_score(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The posterior error, in units of the posterior SD (Schad et al., 2021).
    It is 0 for a posterior whose mean hits the ground truth and far from 0 for one that is
    confidently wrong.
    An absent parameter gets a NaN z-score.

    z_i = (m_i - θ*_i)/σ_i, with σ_i the posterior SD of dataset i.
    """
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means, sds = measure_moments(draws, weights, absent)  # (b, p), (b, p)
    errors = means - ground_truth  # (b, p)
    return errors / sds  # (b, p)


def contraction(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    prior_variances: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The relative reduction in variance from the prior to the posterior (Schad et al., 2021).
    It is 1 for a posterior that collapses to a point, 0 for one as wide as the prior and negative
    for one wider than the prior.
    Each dataset has a prior variance of its own, since priors may differ across datasets.
    An absent parameter gets a NaN contraction.

    contraction_i = 1 - σ_i²/v_i, with σ_i the posterior SD and v_i the prior variance of dataset i.
    """
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    # an infinite prior variance, as of a half-Cauchy prior, would give 1 for every posterior
    valid = np.isfinite(prior_variances) & (prior_variances > 0)  # (b, p)
    if not np.all(valid | absent):
        raise ValueError('a prior variance of a present parameter is not positive and finite')
    _, sds = measure_moments(draws, weights, absent)  # (b, p)
    variances = sds**2  # (b, p)
    contractions = 1 - variances / prior_variances  # (b, p)
    return mask_absent(contractions, ground_truth)  # (b, p)


# =====================================================================================
# helpers
# =====================================================================================
# the steps that several of the scores above share


def _measure_errors(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    absent = find_absent_in_targets(ground_truth)  # (b, p)
    means = measure_mean(draws, weights, absent)  # (b, p)
    return means - ground_truth  # (b, p)


def _count_held(values: np.ndarray) -> np.ndarray:
    return np.count_nonzero(~np.isnan(values), axis=0)  # (p,)


def _average_held(values: np.ndarray) -> np.ndarray:
    """Averages each parameter over the datasets that hold it, NaN where none does,
    since numpy warns on an empty mean.
    """
    held = _count_held(values) >= 1  # (p,)
    averages = np.full(values.shape[1], np.nan)  # (p,)
    # compress keeps the C order, so the means match those over all parameters bitwise
    averages[held] = np.nanmean(values.compress(held, axis=1), axis=0)
    return averages  # (p,)
