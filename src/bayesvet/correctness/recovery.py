"""recovery.py defines functions to check how close a method's posteriors lie to the ground truth.

Parameter recovery asks whether a posterior's point estimate, here its mean, lands near the ground
truth the dataset was simulated from.
Across many datasets, the root-mean-square error (RMSE) measures how far the means miss, the bias
in which direction, and the correlation how faithfully they follow the ground truth.
Per dataset, the z-score and the contraction also read the posterior's standard deviation (SD).
The z-score counts how many SDs the mean misses by, and the contraction measures how much the data
narrowed the prior (Schad et al., 2021).
Every function optionally takes weights from importance sampling, one per draw.
A parameter absent from a dataset, marked by a NaN ground truth, scores NaN there and drops out of
the scores across datasets.

contents:
---------
rmse          measures how far the posterior means lie from the ground truth
nrmse         divides the RMSE by the ground truth's SD, so parameters on different scales compare
bias          averages the signed errors, so errors of opposite sign cancel
correlation   measures how faithfully the posterior means follow the ground truth
z_score       counts the posterior SDs between each posterior mean and its ground truth
contraction   measures how much each posterior narrows the prior
"""

from __future__ import annotations

import numpy as np

from bayesvet.utils import correlate, mask_absent, measure_mean, measure_sd, refuse_invalid

# =====================================================================================
# scores across datasets
# =====================================================================================


def rmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The root of the mean squared difference between posterior mean and ground truth across
    datasets (in the parameter's unit).
    It is 0 when every posterior mean hits its ground truth.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.sqrt(np.nanmean(errors**2, axis=0))  # (p,)


def nrmse(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The RMSE over the ground truth's SD across datasets, which compares parameters on different
    scales.
    It is 0 when every posterior mean hits its ground truth, and about 1 when every posterior mean
    sits at the ground truth's mean.
    """
    root_mean_square = rmse(draws, ground_truth, weights)  # (p,)
    truth_sds = np.sqrt(_measure_truth_variance(ground_truth))  # (p,)
    return root_mean_square / truth_sds  # (p,)


def bias(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The mean of the posterior mean minus the ground truth across datasets (in the parameter's
    unit).
    It is positive for estimates too high and negative for estimates too low, but errors of
    opposite sign cancel.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.nanmean(errors, axis=0)  # (p,)


def correlation(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """Pearson's r of the posterior means and the ground truth across datasets.
    It is 1 when the posterior means order and space the datasets as the ground truth does,
    whatever their shift or scale.
    """
    refuse_invalid(draws, ground_truth)
    means = measure_mean(draws, weights)  # (b, p)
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
    """How many posterior SDs each posterior mean lies from its ground truth.
    It is near 0 for a posterior centered on the ground truth, and far from 0 for a posterior that
    is off, too narrow, or both.
    """
    errors = _measure_errors(draws, ground_truth, weights)  # (b, p)
    return errors / measure_sd(draws, weights)  # (b, p)


def contraction(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """How far each posterior narrows the ground truth's spread across datasets, which stands in
    for the prior.
    It is 1 for a posterior without uncertainty, 0 for one as wide as the ground truth's spread,
    and negative for one wider than it.
    """
    refuse_invalid(draws, ground_truth)
    variances = measure_sd(draws, weights) ** 2  # (b, p)
    truth_variances = _measure_truth_variance(ground_truth)  # (p,)
    contractions = 1 - variances / truth_variances  # (b, p)
    return mask_absent(contractions, ground_truth)  # (b, p)


# =====================================================================================
# helpers
# =====================================================================================
# the steps that several of the functions above share


def _measure_errors(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Each posterior mean minus its ground truth, NaN where the parameter is absent."""
    refuse_invalid(draws, ground_truth)
    return measure_mean(draws, weights) - ground_truth  # (b, p)


def _measure_truth_variance(ground_truth: np.ndarray) -> np.ndarray:
    """The variance of each parameter's ground truth across the datasets that hold it (with
    ddof=1), which stands in for the prior's.
    """
    return np.nanvar(ground_truth, axis=0, ddof=1)  # (p,)
