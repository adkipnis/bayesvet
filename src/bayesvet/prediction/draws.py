"""draws.py defines functions to score a posterior predictive
by its draws of the observed outcomes.

Each posterior draw yields one replicated dataset. Thus, the draws of an outcome, weighted as the
posterior draws are, form its predictive distribution.
The continuous ranked probability score (CRPS) measures how far this distribution lies from the
observed outcome.
The probability integral transform (PIT) checks whether its uncertainty can be trusted.
Under a calibrated prediction, the observed outcome should behave like any other of its draws,
i.e. the PITs of many outcomes should be uniform (like the ranks of the ground truth in
correctness).
A predictive check locates a statistic of the observed outcomes among its values over the
replicated datasets (Gelman et al., 2013).

The CRPS fits a continuous or a count outcome.
The PIT fits any outcome with ordered values, as it breaks ties between a discrete outcome and
its draws at random.
On the outcomes used for fitting the method, every score here is optimistic.
Leave-one-out corrects only the log predictive in `likelihood`.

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
    log_normalize_weights,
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
    Measures how far the predictive distribution lies from the outcome, in the outcome's unit.
    0 only if every draw equals the outcome.
    The absolute error for a single draw (e.g. a point prediction).
    Optimistic when used in-sample.

    `pointwise=True` returns the CRPS per outcome instead.

    Wraps the `loo_score` of arviz-stats 1.3.3.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    refuse_invalid(draws, outcomes)
    # arviz-stats takes one row of s draws per outcome, with their log weights
    rows = np.moveaxis(draws, 1, -1)  # (b, n, s)
    log_weights = log_normalize_weights(weights, draws.shape[:-1])  # (b, s)
    row_log_weights = np.broadcast_to(log_weights[:, None, :], rows.shape)  # (b, n, s)
    # E|X - y| - E|X - X'|/2 of the weighted draws, since the fair CRPS (Ferro, 2014) has no
    # weighted form
    # arviz-stats returns it with its sign flipped, as a score to maximize
    scores = -array_stats.loo_score(
        rows, outcomes, row_log_weights, chain_axis=None, draw_axis=-1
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
    """The PIT of each outcome, i.e. the weighted share of its draws below it.
    0 for an outcome below every draw, 1 for one above every draw.
    Draws tied with the outcome count below by a share drawn uniformly from `rng`.
    Thus, the PITs of a calibrated discrete prediction are uniform too (Czado et al., 2009).
    Optimistic when used in-sample.

    Follows the steps of `loo_pit` in arviz-stats 1.3.3 but operates on chunks of outcomes, so
    that memory demands don't grow with input.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    refuse_invalid(draws, outcomes)
    b, s, n = draws.shape
    normalized = normalize_weights(weights, (b, s))  # (b, s)
    # Σ_s w_s [x_s < y] and Σ_s w_s [x_s = y], one chunk of outcomes at a time
    below = np.empty((b, n))
    tied = np.empty((b, n))
    for dataset in range(b):
        column = normalized[dataset, :, None]  # (s, 1)
        for chunk in split_chunks(n, s):
            block = draws[dataset, :, chunk]  # (s, chunk)
            observed = outcomes[dataset, chunk]  # (chunk,)
            # sum over the draws, adding them in one order whatever the chunk's width
            below[dataset, chunk] = np.sum(column * (block < observed), axis=0)  # (chunk,)
            tied[dataset, chunk] = np.sum(column * (block == observed), axis=0)  # (chunk,)
    # draw u ~ U(0, 1) per outcome in the order of `loo_pit`, so that one seed gives its PITs
    pits = below + rng.uniform(size=(b, n)) * tied  # (b, n)
    return mask_absent(pits, outcomes)  # (b, n)


def coverage(
    pit: np.ndarray,  # (b, n)
    levels: np.ndarray,  # (l,)
) -> np.ndarray:
    """The share of a dataset's outcomes inside the central predictive interval at each level.
    It equals the level for a calibrated prediction. An outcome on the edge of an interval counts
    as inside, and an absent outcome is ignored. NaN if none is present.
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
    """The predictive p-value of each statistic, i.e. the weighted share of its draws at or above
    its observed value.
    The caller computes a statistic (e.g. the maximum outcome) on each replicated dataset and on
    the observed one.
    Near 0 if the prediction falls short of the observed statistic, near 1 if it overshoots it.
    NaN for an absent observed value.
    """
    # the share at or above, a tie counted half, is one minus the share below, a tie counted half
    return 1 - calibration.fractional_ranks(statistics, observed, weights)  # (b, t)
