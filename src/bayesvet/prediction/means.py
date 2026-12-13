"""means.py defines functions to score a predictive by its mean at each observed outcome.

Each metric here is based on a point prediction. We call the predictive mean of an outcome the
(weighted) mean of its draws. A method that is not Bayesian enters its point predictions as one
draw.

The RMSE and R² fit a continuous outcome. The Brier score and the AUC fit a binary outcome coded
as 0 and 1. Its draws may be predicted probabilities or replications of 0 and 1, since both have
the same mean.
When used in-sample, every score here is optimistic.

contents:
---------
rmse   measures how far the predictive means lie from the outcomes
r2     measures the share of variance in the outcomes that the predictive means explain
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
    """The squared error of each predictive mean, as a root mean over a dataset's outcomes.
    Uses the outcome's unit. 0 only if every predictive mean equals its outcome.
    Optimistic when used in-sample.

    Wraps scikit-learn's `root_mean_squared_error`.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    return _score_datasets(root_mean_squared_error, means, outcomes)  # (b,)


def r2(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The coefficient of determination R² is the share of variance in the outcomes that the
    predictive means explain. Meant for continuous outcomes.
    1 if every predictive mean equals its outcome, 0 for means no better than the mean of the
    scored outcomes, negative for worse ones. Optimistic when used in-sample.
    NaN for a dataset of one outcome, with scikit-learn's warning.

    Wraps scikit-learn's `r2_score`.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    # 1 - Σ(y_i - m_i)²/Σ(y_i - ȳ)², with ȳ the mean of the dataset's present outcomes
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
    """The Brier score is the squared error of each predicted probability, averaged over a
    dataset's outcomes.
    0 only if every probability equals its outcome, 1 if every probability is certain of the
    wrong class. A probability of 1/2 scores 1/4 at any outcome. Optimistic when used in-sample.
    Equals the CRPS on replications of 0 and 1.

    `pointwise=True` returns the Brier score per outcome instead.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    _refuse_nonbinary(outcomes)
    scores = np.square(means - outcomes)  # (b, n)
    if pointwise:
        return scores  # (b, n)
    return average_present(scores)  # (b,)


def auc(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The AUC (area under the receiver operating characteristic curve) is the share of a
    dataset's pairs of a 1 and a 0 in which the 1 gets the higher predicted probability (a tie
    counted half).
    1 if every 1 ranks above every 0, 1/2 for a ranking no better than chance, 0 for a reversed
    one. Optimistic when used in-sample.
    NaN for a dataset with only 1s or only 0s, with scikit-learn's warning.

    Wraps scikit-learn's `roc_auc_score`.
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
    refuse_invalid(draws, outcomes)
    return measure_mean(draws, weights)  # (b, n)


def _refuse_nonbinary(outcomes: np.ndarray) -> None:
    """Raises if a present outcome is neither 0 nor 1."""
    binary = (outcomes == 0) | (outcomes == 1) | np.isnan(outcomes)  # (b, n)
    if not np.all(binary):
        raise ValueError('an outcome is neither 0 nor 1')


def _score_datasets(
    metric: Callable[[np.ndarray, np.ndarray], float], means: np.ndarray, outcomes: np.ndarray
) -> np.ndarray:
    """Returns a scikit-learn metric over the present outcomes of each dataset. NaN if none is
    present (scikit-learn takes neither a NaN nor an empty array).
    """
    b = outcomes.shape[0]
    scores = np.full(b, np.nan)
    for dataset in range(b):
        present = ~np.isnan(outcomes[dataset])  # (n,)
        if present.any():
            scores[dataset] = metric(outcomes[dataset, present], means[dataset, present])
    return scores  # (b,)
