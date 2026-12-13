"""means.py defines functions to score a predictive distribution by its mean at each observed
outcome.

Each metric here is based on a point prediction. We call the predictive mean of an outcome the
mean of its draws, weighted as the posterior's draws are. A method that is not Bayesian enters its
point predictions as one draw.

The RMSE and R² fit a continuous outcome. The Brier score and the AUC fit a binary outcome coded
as 0 and 1, whose draws may be probabilities or replications of 0 and 1, since both have the same
mean.
On the outcomes a method was fit to, every score here reads optimistic, since each outcome
informed the draws that predict it.

contents:
---------
rmse   measures how far the predictive means lie from the outcomes
r2     measures the share of the outcomes' variance that the predictive means explain
brier  measures how far the predicted probabilities lie from the outcomes
auc    measures how well the predicted probabilities rank the 1s above the 0s
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error

from bayesvet.utils import average_present, measure_mean, refuse_invalid

# =====================================================================================
# continuous outcomes
# =====================================================================================


def rmse(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The RMSE of the predictive means over a dataset's outcomes, in the outcome's unit.
    It is 0 only for means that all equal their outcomes.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    return _score_datasets(root_mean_squared_error, means, outcomes)  # (b,)


def r2(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The coefficient of determination R², the share of the outcomes' variance that the
    predictive means explain.
    It is 1 for means that all equal their outcomes, 0 for means no better than the mean of the
    scored outcomes and negative for worse ones. It is meant for continuous outcomes.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    # 1 - Σ(y_i - m_i)²/Σ(y_i - ȳ)², with ȳ the mean of the dataset's present outcomes
    # a single outcome has no variance to explain, and scikit-learn returns NaN with a warning
    return _score_datasets(r2_score, means, outcomes)  # (b,)


# =====================================================================================
# binary outcomes
# =====================================================================================


def brier(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """The Brier score of the predicted probabilities, the squared error of each, averaged over a
    dataset's outcomes.
    It is 0 for probabilities that all equal their outcomes and 1 for certainty in the wrong
    class throughout. A probability of 1/2 scores 1/4 at any outcome.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    _refuse_nonbinary(outcomes)
    # an absent outcome's NaN carries into its squared error
    scores = np.square(means - outcomes)  # (b, n)
    if pointwise:
        return scores  # (b, n)
    return average_present(scores)  # (b,)


def auc(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The AUC (area under the receiver operating characteristic curve) of the predicted
    probabilities, the share of a dataset's pairs of a 1 and a 0 in which the 1 gets the higher
    probability, a tie counted half.
    It is 1 for probabilities that rank every 1 above every 0, 1/2 for a ranking no better than
    chance and 0 for a reversed one. A dataset with only 1s or only 0s gets a NaN AUC, with
    scikit-learn's warning.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    _refuse_nonbinary(outcomes)
    return _score_datasets(roc_auc_score, means, outcomes)  # (b,)


# =====================================================================================
# shared steps
# =====================================================================================


def _predict_means(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Returns the predictive mean of each outcome, after refusing a non-finite draw of a present
    outcome or an infinite outcome.
    """
    refuse_invalid(draws, outcomes)
    return measure_mean(draws, weights)  # (b, n)


def _refuse_nonbinary(outcomes: np.ndarray) -> None:
    """Raises if a present outcome is neither 0 nor 1, since a wrong coding yields no score."""
    binary = (outcomes == 0) | (outcomes == 1) | np.isnan(outcomes)  # (b, n)
    if not np.all(binary):
        raise ValueError('an outcome is neither 0 nor 1')


def _score_datasets(
    metric: Callable[[np.ndarray, np.ndarray], float], means: np.ndarray, outcomes: np.ndarray
) -> np.ndarray:
    """Returns a scikit-learn metric of each dataset's present outcomes, NaN for a dataset
    without one, since scikit-learn takes neither a NaN nor an empty array.
    """
    scores = np.full(outcomes.shape[0], np.nan)  # (b,)
    for dataset in range(outcomes.shape[0]):
        present = ~np.isnan(outcomes[dataset])  # (n,)
        if present.any():
            scores[dataset] = metric(outcomes[dataset, present], means[dataset, present])
    return scores  # (b,)
