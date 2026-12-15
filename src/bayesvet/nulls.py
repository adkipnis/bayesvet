"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

There are two variants of the nulls:
- chain-split null: the chains of a reference sampler scored against each other
  (used for autocorrelated draws)
- permutation null: a metric on random permutations of pooled draws
  (used for independent draws)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bayesvet import agreement

# =====================================================================================
# metrics and chain splits
# =====================================================================================

# a function of a candidate's draws and a reference's, a float or one value per parameter
Metric = Callable[[np.ndarray, np.ndarray], float | np.ndarray]

# the chains of each split's candidate half and reference half
_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

# the metrics that take a batch of datasets, which the nulls pass one dataset as a batch of one
# until they take the batch themselves (#60)
_BATCHED = (agreement.mean_difference, agreement.sigma_ratio, agreement.wasserstein)


def _score(metric: Metric, candidate: np.ndarray, reference: np.ndarray) -> float | np.ndarray:
    """The metric's score of one dataset's candidate against its reference."""
    if metric in _BATCHED:
        return metric(candidate[None], reference[None])[0]  # (p,)
    return metric(candidate, reference)  # a float or (p,)


# =====================================================================================
# the comparison
# =====================================================================================


@dataclass(frozen=True)
class Comparison:
    """A two-sample statistic and its permutation null."""

    statistic: float | np.ndarray  # a float or (p,)
    null: np.ndarray  # (permutations,) or (permutations, p)

    def __post_init__(self) -> None:
        # a NaN is never at or above anything, so it would lower the p-value unnoticed
        for name, values in (('statistic', self.statistic), ('null', self.null)):
            if np.any(np.isnan(values)):
                raise ValueError(f'the {name} holds a NaN')

    @property
    def p_value(self) -> float | np.ndarray:
        """The share of the null at or above the statistic.
        The statistic is counted as one more permutation
        (Phipson & Smyth, 2010; https://doi.org/10.2202/1544-6115.1585).

        p = (1 + Σ_j [T_j >= T])/(N + 1), with T the statistic and T_j the metric's score on the
        j-th of N permutations.
        """
        above = np.sum(self.null >= self.statistic, axis=0)  # an int or (p,)
        return (above + 1) / (len(self.null) + 1)


# =====================================================================================
# the chain-split null
# =====================================================================================


def chain_split_null(
    metric: Metric,
    chains: np.ndarray,  # (4, s, p)
) -> float | np.ndarray:
    """The metric's score averaged over the three chain splits.
    To prevent signed scores from averaging out, we average the absolute mean difference
    and the absolute log sigma ratio.
    Each half holds half the reference's draws,
    so the floor lies above the noise of any candidate with the same number of draws.

    null = 1/3 Σ_k M(C_k, R_k), with M the metric, C_k the candidate half (chains 0 and k pooled)
    and R_k the reference half (the other two chains), for k = 1, 2, 3. The mean difference takes
    1/3 Σ_k |M(C_k, R_k)| and the sigma ratio exp(1/3 Σ_k |log M(C_k, R_k)|).
    """
    scores = np.array([_score(metric, *split) for split in split_chains(chains)])  # (3, p) or (3,)
    if metric is agreement.mean_difference:
        return np.abs(scores).mean(axis=0)  # (p,)
    if metric is agreement.sigma_ratio:
        return np.exp(np.abs(np.log(scores)).mean(axis=0))  # (p,)
    return scores.mean(axis=0)  # (p,) or a float


def split_chains(
    chains: np.ndarray,  # (4, s, p)
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """The three ways to split four chains two against two, as (candidate, reference) pairs."""
    if len(chains) != 4:
        raise ValueError(f'the chain splits take four chains, not {len(chains)}')
    splits = []
    for candidate_chains, reference_chains in _SPLITS:
        candidate = np.concatenate(chains[list(candidate_chains)])  # (2s, p)
        reference = np.concatenate(chains[list(reference_chains)])  # (2s, p)
        splits.append((candidate, reference))
    return tuple(splits)


# =====================================================================================
# the permutation null
# =====================================================================================


def permutation_null(
    metric: Metric,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
    permutations: int = 200,
) -> Comparison:
    """The metric's score on the draws from the candidate and the reference.
    The null holds the metric's scores on random permutations of the pooled draws.
    """
    observed = _score(metric, candidate, reference)
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    s = len(candidate)
    null = np.empty((permutations, *np.shape(observed)))  # (permutations,) or (permutations, p)
    for permutation in range(permutations):
        shuffled = rng.permutation(pooled)  # (s + s', p)
        null[permutation] = _score(metric, shuffled[:s], shuffled[s:])
    return Comparison(statistic=observed, null=null)
