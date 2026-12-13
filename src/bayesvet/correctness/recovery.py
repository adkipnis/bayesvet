"""recovery.py defines functions to check how close a method's posteriors lie to the ground truth.

Each recovery method is based on a point estimate from the posterior. We call the (posterior) error
the difference between the posterior mean and the ground truth.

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

from bayesvet.utils import (
    correlate,
    mask_absent,
    measure_mean,
    measure_moments,
    refuse_infinite,
)

# =====================================================================================
# scores across datasets
# =====================================================================================


def bias(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The posterior error, averaged across datasets.
    It is positive for a method that overestimates the ground truth and negative for one that
    underestimates it. Errors of opposite sign cancel.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.nanmean(errors, axis=0)  # (p,)


def rmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The squared posterior error, as a root mean across datasets.
    It is 0 for a method whose posterior means hit the ground truth.
    Unlike in the bias, errors of opposite sign do not cancel.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.sqrt(np.nanmean(errors**2, axis=0))  # (p,)


def nrmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The RMSE in units of the ground truth's SD across datasets.
    It is 0 for a method whose posterior means hit the ground truth and about 1 for one that always
    guesses the ground truth's average.
    """
    root_mean_square = rmse(draws, ground_truth, weights)  # (p,)
    truth_sds = np.nanstd(ground_truth, axis=0, ddof=1)  # (p,)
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
    """
    refuse_infinite(ground_truth)
    means = measure_mean(draws, weights, absent=np.isnan(ground_truth))  # (b, p)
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
    confidently wrong. An absent parameter gets a NaN z-score.
    """
    refuse_infinite(ground_truth)
    means, sds = measure_moments(draws, weights, absent=np.isnan(ground_truth))  # (b, p), (b, p)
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
    for one wider than the prior. Each dataset has a prior variance of its own,
    since priors may differ across datasets. An absent parameter gets a NaN contraction.
    """
    refuse_infinite(ground_truth)
    # an infinite prior variance, as of a half-Cauchy prior, would give 1 for every posterior
    valid = np.isfinite(prior_variances) & (prior_variances > 0)  # (b, p)
    if not np.all(valid | np.isnan(ground_truth)):
        raise ValueError('a prior variance of a present parameter is not positive and finite')
    _, sds = measure_moments(draws, weights, absent=np.isnan(ground_truth))  # (b, p)
    variances = sds**2  # (b, p)
    contractions = 1 - variances / prior_variances  # (b, p)
    return mask_absent(contractions, ground_truth)  # (b, p)


# =====================================================================================
# helpers
# =====================================================================================
# the step that several of the scores above share


def _measure_errors(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    refuse_infinite(ground_truth)
    means = measure_mean(draws, weights, absent=np.isnan(ground_truth))  # (b, p)
    return means - ground_truth  # (b, p)
