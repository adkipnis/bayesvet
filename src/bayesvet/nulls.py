"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

Each null takes the draws of b datasets, with the draws on axis 1 and the parameters on the last
axis, and passes them to the metric as one batch. A parameter whose reference draws are all NaN in
a dataset is absent there, and the metrics per parameter score it NaN in every null.

There are three variants of the nulls:
- chain-split null: the chains of a reference sampler scored against each other
  (used for autocorrelated draws)
- random-split null: random halves of a reference's draws scored against each other
  (used for independent draws, e.g. from variational inference)
- permutation null: a metric on random permutations of pooled draws
  (used for independent draws of an unweighted candidate)

contents:
---------
Comparison          a statistic, its permutation null and their p-value
chain_split_null    the floor from the chains of a reference sampler
split_chains        the three ways to split four chains two against two
random_split_null   the floor from random halves of a reference's draws
permutation_null    the statistic against random permutations of the pooled draws
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from bayesvet import agreement
from bayesvet.utils import find_absent_in_draws

# =====================================================================================
# metrics and splits
# =====================================================================================

# a function of a candidate's draws (b, s, p) and a reference's (b, s', p),
# one value per dataset (b,) or per dataset and parameter (b, p)
Metric = Callable[[np.ndarray, np.ndarray], np.ndarray]

# the chains of each split's candidate half and reference half
_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


# =====================================================================================
# the comparison
# =====================================================================================


@dataclass(frozen=True)
class Comparison:
    """A two-sample statistic and its permutation null."""

    statistic: np.ndarray  # (b, p) or (b,)
    null: np.ndarray  # (permutations, b, p) or (permutations, b)

    def __post_init__(self) -> None:
        # a NaN is never at or above anything, so it would lower the p-value unnoticed,
        # unless it marks an absent parameter in the statistic and in the whole null together
        nan_statistic = np.isnan(self.statistic)  # (b, p) or (b,)
        nan_null = np.isnan(self.null)  # (permutations, b, p) or (permutations, b)
        absent = nan_statistic & nan_null.all(axis=0)  # (b, p) or (b,)
        if np.any(nan_statistic & ~absent):
            raise ValueError('the statistic holds a NaN where the null does not')
        if np.any(nan_null & ~absent):
            raise ValueError('the null holds a NaN where the statistic does not')

    @property
    def p_value(self) -> np.ndarray:
        """The share of the null at or above the statistic, NaN where a parameter is absent.
        The statistic is counted as one more permutation
        (Phipson & Smyth, 2010; https://doi.org/10.2202/1544-6115.1585).

        p = (1 + Σ_j [T_j >= T])/(N + 1), with T the statistic and T_j the metric's score on the
        j-th of N permutations.
        """
        above = np.sum(self.null >= self.statistic, axis=0)  # (b, p) or (b,)
        p_values = (above + 1) / (len(self.null) + 1)  # (b, p) or (b,)
        # only an absent parameter's statistic is NaN, which nothing lies at or above
        return np.where(np.isnan(self.statistic), np.nan, p_values)  # (b, p) or (b,)


# =====================================================================================
# the chain-split null
# =====================================================================================


def chain_split_null(
    metric: Metric,
    chains: np.ndarray,  # (b, 4, s, p)
) -> np.ndarray:
    """The metric's score averaged over the three chain splits of each dataset.
    Each half holds half the reference's draws,
    so the floor lies above the noise of a candidate with as many draws as the reference.
    A weighted candidate's noise is that of its effective sample size (ESS),
    Kish's 1/Σw² of its normalized weights w, not that of its s draws.
    """
    return _average_splits(metric, partial(_split_chains, chains))  # (b, p) or (b,)


def split_chains(
    chains: np.ndarray,  # (b, 4, s, p)
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """The three ways to split four chains two against two, as (candidate, reference) pairs."""
    return tuple(_split_chains(chains, split) for split in range(len(_SPLITS)))


def _split_chains(
    chains: np.ndarray,  # (b, 4, s, p)
    split: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One of the three ways to split four chains two against two, as a (candidate, reference)
    pair.
    """
    b, c, s, p = chains.shape
    if c != 4:
        raise ValueError(f'the chain splits take four chains, not {c}')
    candidate_chains, reference_chains = _SPLITS[split]
    # np.take copies the two chains side by side, so the reshape needs no second copy
    candidate_half = np.take(chains, candidate_chains, axis=1).reshape(b, 2 * s, p)
    reference_half = np.take(chains, reference_chains, axis=1).reshape(b, 2 * s, p)
    return candidate_half, reference_half


def _average_splits(
    metric: Metric,
    build_split: Callable[[int], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """The metric's score averaged over the splits of the reference into two halves.

    null = 1/K Σ_k M(C_k, R_k), with M the metric and C_k and R_k the candidate and reference halves
    of the k-th of K splits.
    """
    # each split is built for its metric call and dropped after it, so a null holds one split
    scores = np.stack([metric(*build_split(split)) for split in range(len(_SPLITS))])
    return _average_folded(metric, scores)  # (b, p) or (b,)


def _average_folded(
    metric: Metric,
    scores: np.ndarray,  # the K scores stacked on axis 0
) -> np.ndarray:
    """The mean of the metric's K scores, with a signed metric folded so that a departure in
    either direction raises it. Only the metrics themselves are recognized, so a wrapped signed
    metric averages its signed scores.

    The mean difference takes 1/K Σ_k |M_k| and the sigma ratio exp(1/K Σ_k |log M_k|), with M_k
    the k-th of the metric's K scores.
    """
    if metric is agreement.mean_difference:
        return np.abs(scores).mean(axis=0)  # (b, p)
    if metric is agreement.sigma_ratio:
        return np.exp(np.abs(np.log(scores)).mean(axis=0))  # (b, p)
    return scores.mean(axis=0)  # (b, p) or (b,)


# =====================================================================================
# the random-split null
# =====================================================================================


def random_split_null(
    metric: Metric,
    reference: np.ndarray,  # (b, s', p)
    rng: np.random.Generator,
) -> np.ndarray:
    """The metric's score averaged over three random splits of each dataset's reference draws.
    Each split permutes the s' draws alike in every dataset,
    and the candidate half takes the first ⌊s'/2⌋ of them.
    Each half holds half the reference's draws,
    so the floor lies above the noise of a candidate with as many draws as the reference.
    A weighted candidate's noise is that of its ESS, Kish's 1/Σw² of its normalized weights w,
    not that of its s draws.
    """
    # as many splits as the chain-split null averages, all drawn before the metric scores one,
    # so that a metric which shares the generator draws after them
    orders = [rng.permutation(reference.shape[1]) for _ in range(len(_SPLITS))]  # (s',) each
    return _average_splits(metric, partial(_split_randomly, reference, orders))  # (b, p) or (b,)


def _split_randomly(
    reference: np.ndarray,  # (b, s', p)
    orders: list[np.ndarray],
    split: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One random split of the reference's draws, as a (candidate, reference) pair."""
    order = orders[split]  # (s',)
    half = len(order) // 2
    # np.take keeps each dataset's draws side by side, as the metrics read them
    candidate_half = np.take(reference, order[:half], axis=1)  # (b, ⌊s'/2⌋, p)
    reference_half = np.take(reference, order[half:], axis=1)  # (b, s' - ⌊s'/2⌋, p)
    return candidate_half, reference_half


# =====================================================================================
# the permutation null
# =====================================================================================


def permutation_null(
    metric: Metric,
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    rng: np.random.Generator,
    permutations: int = 200,
) -> Comparison:
    """The metric's score on the draws from the candidate and the reference.
    The null holds the metric's scores on random permutations of the pooled draws,
    each permutation shared by every dataset.
    A signed metric's statistic and null are folded as in the split nulls,
    so that its p-value counts a departure in either direction.
    It takes no weights, since a weighted candidate's draws come from its proposal and are not
    exchangeable with the reference's. A weighted candidate takes the chain-split null against
    an MCMC reference and the random-split null against a reference of independent draws.
    """
    observed = metric(candidate, reference)  # (b, p) or (b,)
    # the candidate's draws at an absent parameter become NaN,
    # so that every shuffled reference half marks it absent too
    absent = find_absent_in_draws(reference)  # (b, p)
    blanked = np.where(absent[:, None, :], np.nan, candidate)  # (b, s, p)
    pooled = np.concatenate([blanked, reference], axis=1)  # (b, s + s', p)
    s = candidate.shape[1]
    null = np.empty((permutations, *observed.shape))  # (permutations, b, p) or (permutations, b)
    for permutation in range(permutations):
        order = rng.permutation(pooled.shape[1])  # (s + s',)
        shuffled = pooled[:, order]  # (b, s + s', p)
        null[permutation] = metric(shuffled[:, :s], shuffled[:, s:])
    # the average of one score folds that score alone
    folded_observed = _average_folded(metric, observed[None])  # (b, p) or (b,)
    folded_null = _average_folded(metric, null[None])  # (permutations, b, p) or (permutations, b)
    return Comparison(statistic=folded_observed, null=folded_null)
