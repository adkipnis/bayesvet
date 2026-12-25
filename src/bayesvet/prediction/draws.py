"""draws.py defines functions to score a predictive by its replications of the observed outcomes.

Each posterior draw yields one replicated dataset, and the corresponding replicated outcomes form
the predictive distribution. The continuous ranked probability score (CRPS) measures how far this
distribution lies from each observed outcome. The probability integral transform (PIT) checks
whether the uncertainty of the predictive can be trusted. Under a calibrated prediction,
the observed outcome should behave like any other of its replications, i.e. the PITs of many
outcomes should be uniform. A predictive check locates a statistic of the observed outcomes among
the replicated outcomes (Gelman et al., 2013).

The CRPS applies to a continuous or a count outcome. The PIT applies to any outcome with ordered
values. When run on in-sample replications, every score here is optimistic.
Leave-one-out corrects only the log predictive in `likelihood`.

contents:
---------
crps                      measures how far the predictive distribution lies from each outcome
pit                       gets the position of each outcome within its predictive distribution
coverage                  measures how often predictive intervals hold the outcomes
coverage_error            averages the error between observed and nominal coverage
absolute_coverage_error   removes the sign before averaging, so symmetrical errors do not cancel
predictive_p_value        gets the position of an observed statistic within its replications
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
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """The CRPS of the (weighted) replications, averaged over a dataset's outcomes.
    Measures how far the predictive distribution lies from the outcome, using the outcome's unit.
    0 only if every replication equals the outcome. Optimistic when used in-sample.
    We use the empirical CRPS, as the fair CRPS (Ferro, 2014) has no weighted form.

    CRPS = E|X - y| - E|X - X'|/2, with X and X' independent replications of the outcome y.

    `pointwise=True` returns the CRPS per outcome instead.

    Wraps the `loo_score` of arviz-stats 1.3.3.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    refuse_invalid(replications, outcomes)
    log_weights = log_normalize_weights(weights, replications.shape[:-1])  # (b, s)
    outcome_log_weights = np.broadcast_to(log_weights[..., None], replications.shape)  # (b, s, n)
    # arviz-stats returns the CRPS with its sign flipped (as a score to maximize)
    scores = -array_stats.loo_score(
        replications, outcomes, outcome_log_weights, chain_axis=None, draw_axis=-2
    )  # (b, n)
    scores = mask_absent(scores, outcomes)  # (b, n)
    if pointwise:
        return scores  # (b, n)
    return average_present(scores)  # (b,)


# =====================================================================================
# calibration
# =====================================================================================


def pit(
    replications: np.ndarray,  # (b, s, n)
    outcomes: np.ndarray,  # (b, n)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The PIT of each outcome is the (weighted) share of its replications below it.
    0 for an outcome below every replication, 1 for one above every replication.
    Ties place the PIT uniformly at random between the share of replications below the outcome
    and the share at or below it.
    Thus, the PITs of a calibrated discrete prediction are uniform too (Czado et al., 2009).
    Optimistic when used in-sample.

    PIT = P(X < y) + u P(X = y), with X a replication of the outcome y and u ~ U(0, 1).

    Follows the steps of `loo_pit` in arviz-stats 1.3.3 but operates on chunks of outcomes, so
    that memory demands don't grow with input.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    refuse_invalid(replications, outcomes)
    b, s, n = replications.shape
    normalized = normalize_weights(weights, (b, s))  # (b, s)
    # Σ_s w_s [x_s < y] and Σ_s w_s [x_s = y], one chunk of outcomes at a time
    below = np.empty((b, n))
    tied = np.empty((b, n))
    for dataset in range(b):
        column = normalized[dataset, :, None]  # (s, 1)
        for chunk in split_chunks(n, s):
            block = replications[dataset, :, chunk]  # (s, chunk)
            observed = outcomes[dataset, chunk]  # (chunk,)
            below[dataset, chunk] = np.sum(column * (block < observed), axis=0)  # (chunk,)
            tied[dataset, chunk] = np.sum(column * (block == observed), axis=0)  # (chunk,)
    # draw u ~ U(0, 1) per outcome in the order of `loo_pit`
    pits = below + rng.uniform(size=(b, n)) * tied  # (b, n)
    return mask_absent(pits, outcomes)  # (b, n)


def coverage(
    pit: np.ndarray,  # (b, n)
    levels: np.ndarray,  # (levels,)
) -> np.ndarray:
    """The share of a dataset's outcomes inside the central predictive interval at each level.
    It equals the level for a calibrated prediction. An outcome on the edge of an interval counts
    as inside, and an absent outcome is ignored. NaN if none is present.

    coverage(α) = 1/n Σ_i [(1 - α)/2 <= PIT_i <= (1 + α)/2], with PIT_i the PIT of outcome y_i and
    α the level (e.g. 0.95).
    """
    # correctness reads coverage off the ranks of b datasets, here the PITs of n outcomes
    return calibration.coverage(pit.T, levels).T  # (b, levels)


def coverage_error(
    pit: np.ndarray,  # (b, n)
) -> np.ndarray:
    """The mean difference between observed and nominal coverage over every predictive interval
    from 50% to 99%. It is 0 for a calibrated prediction, negative for intervals that are too
    narrow and positive for intervals that are too wide. Errors of opposite sign cancel.

    coverage-error = 1/L Σ_α (c_α - α), with c_α the coverage at each of the L levels
    α = 0.50, 0.51, ..., 0.99.
    """
    return calibration.coverage_error(pit.T)  # (b,)


def absolute_coverage_error(
    pit: np.ndarray,  # (b, n)
) -> np.ndarray:
    """The mean absolute difference between observed and nominal coverage over the same
    intervals, so errors of opposite sign do not cancel. Even a calibrated prediction scores
    above 0, and more so on fewer outcomes, so compare methods at equal n.

    absolute-coverage-error = 1/L Σ_α |c_α - α|, over the same L levels.
    """
    return calibration.absolute_coverage_error(pit.T)  # (b,)


# =====================================================================================
# predictive checks
# =====================================================================================


def predictive_p_value(
    statistics: np.ndarray,  # (b, s, stats)
    observed: np.ndarray,  # (b, stats)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    """The predictive p-value of each statistic, i.e. the weighted share of its replicated values at
    or above its observed value (a tie counted half). The caller computes a statistic (e.g. the
    maximum outcome) on each replicated dataset and on the observed one. Near 0 if the prediction
    falls short of the observed statistic, near 1 if it overshoots it. NaN for an absent observed
    value.

    p = P(T(X) > T(y)) + P(T(X) = T(y))/2, with X a replicated dataset, y the observed one and T
    the statistic.
    """
    return 1 - calibration.fractional_ranks(statistics, observed, weights)  # (b, stats)
