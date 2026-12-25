"""means.py defines functions to score a predictive by comparing its mean with observed outcomes.

Each metric here is based on a point prediction, the predictive mean m_i of each outcome y_i. We
estimate it by the (weighted) mean of the draws, which may be replications or the conditional
means of the outcome given each posterior draw (e.g. the probability of a 1 for a binary outcome).
Both estimate the same predictive mean (but the conditional means are less noisy). Each sum in
the formulas below runs over the n present outcomes of a dataset.

The RMSE and R² apply to a continuous outcome. The Brier score and the AUC apply to a binary
outcome coded as 0 and 1, whose predictive mean is the predicted probability of a 1.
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

from bayesvet.summaries import measure_mean
from bayesvet.utils import average_present, find_absent_in_targets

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

    RMSE = √(1/n Σ_i (y_i - m_i)²)

    Wraps scikit-learn's `root_mean_squared_error`.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    return _score_with_sklearn(means, outcomes, metric=root_mean_squared_error)  # (b,)


def r2(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The coefficient of determination R² is the share of variance in the outcomes that the
    predictive means explain. Meant for continuous outcomes. 1 if every predictive mean equals
    its outcome. If the average observed outcome is an equally good prediction, R² is 0. It is
    negative if the predictive means are even worse. Optimistic when used in-sample.
    NaN for a dataset of one outcome, with scikit-learn's warning.

    R² = 1 - Σ(y_i - m_i)²/Σ(y_i - ȳ)², with ȳ the average observed outcome.

    Wraps scikit-learn's `r2_score`.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    return _score_with_sklearn(means, outcomes, metric=r2_score)  # (b,)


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
    dataset's outcomes. 0 only if every probability equals its outcome, 1 if every probability
    is certain of the wrong class. A probability of 1/2 scores 1/4 at any outcome. Optimistic
    when used in-sample. Equal to the CRPS when its `replications` are binary.

    Brier = 1/n Σ_i (y_i - m_i)²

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
    """The AUC is the area under the receiver operating characteristic (ROC) curve. For each
    probability threshold for classifying an outcome as 1, the ROC curve plots the sensitivity
    (i.e. the true positive rate) against 1 - specificity (i.e. the false positive rate).
    Effectively, the AUC is the share of a dataset's pairs of 1 and 0 in which the 1 ranks higher
    under the predictive (a tie counts as half). 1 if every 1 ranks above every 0, 1/2 for a
    ranking no better than chance, 0 for a reversed one. Optimistic when used in-sample. NaN for
    a dataset with only 1s or only 0s, with scikit-learn's warning.

    AUC = 1/(n_1 · n_0) Σ_{y_i=1} Σ_{y_j=0} ([m_i > m_j] + [m_i = m_j]/2)

    Wraps scikit-learn's `roc_auc_score`.
    """
    means = _predict_means(draws, outcomes, weights)  # (b, n)
    _refuse_nonbinary(outcomes)
    return _score_with_sklearn(means, outcomes, metric=roc_auc_score)  # (b,)


# =====================================================================================
# shared steps
# =====================================================================================


def _predict_means(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    absent = find_absent_in_targets(outcomes)  # (b, n)
    return measure_mean(draws, weights, absent)  # (b, n)


def _refuse_nonbinary(outcomes: np.ndarray) -> None:
    """Raises if a present outcome is neither 0 nor 1."""
    binary = (outcomes == 0) | (outcomes == 1) | np.isnan(outcomes)  # (b, n)
    if not np.all(binary):
        raise ValueError('an outcome is neither 0 nor 1')


def _score_with_sklearn(
    means: np.ndarray, outcomes: np.ndarray, *, metric: Callable[[np.ndarray, np.ndarray], float]
) -> np.ndarray:
    """Returns a scikit-learn metric over the present outcomes of each dataset. NaN if none is
    present (scikit-learn takes neither a NaN nor an empty array).
    """
    b = len(outcomes)
    scores = np.full(b, np.nan)
    for i in range(b):
        present = ~np.isnan(outcomes[i])  # (n,)
        if present.any():
            scores[i] = metric(outcomes[i, present], means[i, present])
    return scores  # (b,)
