"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

Two nulls give the floor:
- chain-split null (a reference's chains scored against each other, for autocorrelated draws)
- permutation null (a statistic on shuffles of the pooled draws, for independent draws)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bayesvet import agreement

# =====================================================================================
# statistics and chain splits
# =====================================================================================

# a function of a candidate's draws and a reference's, a float or one value per parameter
TwoSampleStatistic = Callable[[np.ndarray, np.ndarray], float | np.ndarray]

# the chains of each split's candidate half and reference half
_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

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
        """The share of the null at or above the statistic, the statistic counted as one more
        permutation (Phipson and Smyth 2010, https://doi.org/10.2202/1544-6115.1585).
        """
        above = np.sum(self.null >= self.statistic, axis=0)  # an int or (p,)
        return (above + 1) / (len(self.null) + 1)


# =====================================================================================
# the chain-split null
# =====================================================================================


def chainSplitNull(
    metric: TwoSampleStatistic,
    chains: np.ndarray,  # (4, s, p)
) -> float | np.ndarray:
    """The metric's score on the three chain splits, averaged.
    Each half holds half the reference's draws, so the floor is conservative:
    it lies above the noise of a candidate with as many draws as the reference.
    The mean difference is averaged by its absolute size and the sigma ratio by its absolute
    logarithm, so a signed floor does not average to no difference.
    Both are recognized by identity, so a wrapped one is averaged as it is.
    """
    scores = np.array([metric(*split) for split in splitChains(chains)])  # (3, p) or (3,)
    if metric is agreement.meanDifference:
        return np.abs(scores).mean(axis=0)  # (p,)
    if metric is agreement.sigmaRatio:
        # reported as a ratio of at least 1
        return np.exp(np.abs(np.log(scores)).mean(axis=0))  # (p,)
    return scores.mean(axis=0)  # (p,) or a float


def splitChains(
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


def permutationNull(
    statistic: TwoSampleStatistic,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
    permutations: int = 200,
) -> Comparison:
    """The statistic on the candidate's and the reference's draws, beside its null:
    the statistic on shuffles of their pooled draws, each split back at the candidate's size.
    The p-value counts only the upper tail, so it suits a statistic that grows with the
    difference (e.g. the Wasserstein-1 distance or the classifier two-sample test).
    """
    observed = statistic(candidate, reference)
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    s = len(candidate)
    null = np.empty((permutations, *np.shape(observed)))  # (permutations,) or (permutations, p)
    for permutation in range(permutations):
        shuffled = rng.permutation(pooled)  # (s + s', p)
        null[permutation] = statistic(shuffled[:s], shuffled[s:])
    return Comparison(statistic=observed, null=null)
