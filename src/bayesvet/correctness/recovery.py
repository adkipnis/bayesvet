"""recovery.py defines how far a method's posteriors lie from the ground truth.

Each metric takes the draws of b posteriors (one per simulated dataset) and the ground truth each
dataset was drawn from. The first four score the posterior means across datasets, and the last
two score each posterior by its mean and standard deviation (SD).
A parameter absent from a dataset, marked by a NaN ground truth, scores NaN there and drops out
of the metrics across datasets.

contents:
---------
rmse          scores the posterior means by their root-mean-square error (RMSE)
nrmse         scores the posterior means by the RMSE over the ground truth's SD
bias          scores the posterior means by their mean signed error
correlation   scores the posterior means by Pearson's r with the ground truth
z_score       scores each posterior by how many SDs its mean lies from the ground truth
contraction   scores each posterior by how far it narrows the ground truth's spread
"""

from __future__ import annotations

import numpy as np

from bayesvet.utils import correlate, mask_absent, measure_mean, measure_sd, refuse_invalid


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
    spread = np.sqrt(_measure_truth_variance(ground_truth))  # (p,)
    return root_mean_square / spread  # (p,)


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
    return np.nanmean(_measure_errors(draws, ground_truth, weights), axis=0)  # (p,)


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


def z_score(
    draws: np.ndarray,  # (b, s, p)
    ground_truth: np.ndarray,  # (b, p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """How many posterior SDs each posterior mean lies from its ground truth
    (Schad, Betancourt & Vasishth, 2021, https://doi.org/10.1037/met0000275).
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
    for the prior (Schad, Betancourt & Vasishth, 2021).
    It is 1 for a posterior without uncertainty, 0 for one as wide as the ground truth's spread,
    and negative for one wider than it.
    """
    refuse_invalid(draws, ground_truth)
    # 1 - the posterior variance over the ground truth's variance
    variances = measure_sd(draws, weights) ** 2  # (b, p)
    spread = _measure_truth_variance(ground_truth)  # (p,)
    contractions = 1 - variances / spread  # (b, p)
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
