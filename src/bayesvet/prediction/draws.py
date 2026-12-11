"""draws.py defines functions to score a predictive distribution by its draws of the observed
outcomes.

Each draw of a posterior yields one replicated dataset, so an outcome's draws, weighted as the
posterior's draws are, form its predictive distribution.
The continuous ranked probability score (CRPS) measures how far that distribution lies from the
outcome.
The probability integral transform (PIT) checks whether its uncertainty can be trusted: under a
calibrated prediction the outcome behaves like any other of its draws, so the PITs of many
outcomes are uniform, as the ranks of the ground truth are in correctness.
A predictive check locates a statistic of the outcomes among its draws over the replicated
datasets (Gelman et al., 2013).

The CRPS fits a continuous or a count outcome. The PIT fits any outcome whose values are ordered,
since it breaks the ties of a discrete outcome with its draws at random.
On the outcomes a method was fit to, every score here reads optimistic, since each outcome
informed the draws that predict it. Leave-one-out corrects only the log score of `likelihood`.

contents:
---------
crps                      measures how far the predictive distribution lies from each outcome
pit                       gets the position of each outcome within its predictive distribution
coverage                  measures how often predictive intervals hold the outcomes
coverage_error            averages the error between observed and nominal coverage
absolute_coverage_error   removes the sign before averaging, so symmetrical errors do not cancel
predictive_p_value        gets the position of an observed statistic within its draws
"""

from __future__ import annotations

import numpy as np
from arviz_stats.base import array_stats

from bayesvet.correctness import calibration
from bayesvet.utils import (
    average_present,
    mask_absent,
    normalize_weights,
    refuse_invalid,
    split_chunks,
)

# =====================================================================================
# proper scores
# =====================================================================================


def crps(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """The CRPS of the weighted draws, averaged over a dataset's outcomes.
    It measures in the outcome's unit how far the predictive distribution lies from the outcome,
    and it is 0 only for draws that all equal it. At one draw it is the absolute error, so a point
    prediction scores on the same scale.
    On the outcomes a method was fit to it reads optimistic.
    """
    refuse_invalid(draws, outcomes)
    rows, log_weights = _arrange_rows(draws, weights)  # (b, n, s)
    # E|X - y| - E|X - X'|/2 of the weighted draws, since the fair CRPS (Ferro, 2014) has no
    # weighted form
    # arviz-stats returns it with its sign flipped, as a score to maximize
    scores = -array_stats.loo_score(
        rows, outcomes, log_weights, chain_axis=None, draw_axis=-1
    )  # (b, n)
    scores = mask_absent(scores, outcomes)  # (b, n)
    if pointwise:
        return scores  # (b, n)
    return average_present(scores)  # (b,)


# =====================================================================================
# calibration
# =====================================================================================


def pit(
    draws: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The PIT of each outcome, the weighted share of its draws below it.
    It is 0 for an outcome below every draw and 1 for one above every draw.
    The draws tied with the outcome count below by a share drawn uniformly from `rng`, so the PITs
    of a calibrated discrete prediction are uniform too (Czado et al., 2009).
    On the outcomes a method was fit to it reads optimistic.
    It takes the sums of arviz-stats 1.3.3's `loo_pit` on chunks of outcomes, so that its memory
    does not grow with the input
    (https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py).
    """
    refuse_invalid(draws, outcomes)
    b, s, n = draws.shape
    normalized = normalize_weights(weights, (b, s))  # (b, s)
    # Σ_s w_s [x_s < y] and Σ_s w_s [x_s = y], one dataset's chunk of outcomes at a time
    below = np.empty((b, n))  # (b, n)
    tied = np.empty((b, n))  # (b, n)
    # a sum over the draws adds them in one order whatever the chunk's width, unlike a matrix
    # product, so the chunks do not change the PITs
    for dataset in range(b):
        column = normalized[dataset, :, None]  # (s, 1)
        for chunk in split_chunks(n, s):
            block = draws[dataset, :, chunk]  # (s, chunk)
            observed = outcomes[dataset, chunk]  # (chunk,)
            below[dataset, chunk] = np.sum(column * (block < observed), axis=0)  # (chunk,)
            tied[dataset, chunk] = np.sum(column * (block == observed), axis=0)  # (chunk,)
    # u ~ U(0, 1) per outcome, drawn as arviz-stats' `loo_pit` draws it, so that one seed gives
    # its PITs
    pits = below + rng.uniform(size=(b, n)) * tied  # (b, n)
    # an absent outcome lies above no draw
    return mask_absent(pits, outcomes)  # (b, n)


def coverage(
    pit: np.ndarray,  # (b, n)
    levels: np.ndarray,  # (l,)
) -> np.ndarray:
    """The share of a dataset's outcomes inside the central predictive interval at each level.
    It equals the level for a calibrated prediction. An outcome on the edge of an interval counts
    as inside, and an absent outcome is ignored.
    """
    # correctness reads coverage off the ranks of b datasets, here the PITs of n outcomes
    return calibration.coverage(pit.T, levels).T  # (b, l)


def coverage_error(
    pit: np.ndarray,  # (b, n)
) -> np.ndarray:
    """The mean difference between observed and nominal coverage over every predictive interval
    from 50% to 99%.
    It is 0 for a calibrated prediction, negative for intervals that are too narrow and positive
    for intervals that are too wide. Errors of opposite sign cancel.
    """
    return calibration.coverage_error(pit.T)  # (b,)


def absolute_coverage_error(
    pit: np.ndarray,  # (b, n)
) -> np.ndarray:
    """The mean absolute difference between observed and nominal coverage over the same
    intervals, so errors of opposite sign do not cancel. Even a calibrated prediction scores
    above 0, and more so on fewer outcomes, so compare methods at equal n.
    """
    return calibration.absolute_coverage_error(pit.T)  # (b,)


# =====================================================================================
# predictive checks
# =====================================================================================


def predictive_p_value(
    statistics: np.ndarray,  # (b, s, t)
    observed: np.ndarray,  # (b, t)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The predictive p-value of each statistic, the weighted share of its draws at or above its
    observed value, a tie counted half.
    The caller computes a statistic (e.g. the outcomes' maximum) on each replicated dataset and on
    the observed one. A value near 0 says the prediction falls short of the observed statistic,
    and a value near 1 that it overshoots it. An absent observed value gets a NaN p-value.
    """
    # the share at or above, a tie counted half, is one minus the share below, a tie counted half
    return 1 - calibration.fractional_ranks(statistics, observed, weights)  # (b, t)


# =====================================================================================
# shared steps
# =====================================================================================


def _arrange_rows(draws: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Returns one row of s draws per outcome and the log of their normalized weights, the
    layout arviz-stats takes.
    """
    b, s, n = draws.shape
    rows = np.moveaxis(draws, 1, -1)  # (b, n, s)
    if weights is None:
        log_weights = np.zeros((b, s))  # (b, s)
    else:
        normalized = normalize_weights(weights, (b, s))  # (b, s)
        # a weight of 0 enters as the log -inf, without a warning
        log_weights = np.log(normalized, out=np.full((b, s), -np.inf), where=normalized > 0)
    return rows, np.broadcast_to(log_weights[:, None, :], (b, n, s))  # (b, n, s)
