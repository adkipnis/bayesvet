"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

pipeline:
---------
a reference's four chains
-> three splits of two chains against two, chain 0 in the method half    splitChains
-> a metric on each split, averaged, the signed ones by their size       chainSplitNull

two samples
-> a statistic on them and on shuffles of their pooled draws             permutationNull
-> refused if the statistic or the shuffles' statistics hold a NaN       Comparison
-> the share of the shuffles' statistics at or above it                  Comparison.p_value
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bayesvet import agreement

# =====================================================================================
# statistics and chain splits
# =====================================================================================

# a function of a method's draws and a reference's, a float or one value per parameter
TwoSampleStatistic = Callable[[np.ndarray, np.ndarray], float | np.ndarray]

# the chains of each split's method half and reference half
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


def chainSplitNull(metric: TwoSampleStatistic, chains: np.ndarray) -> float | np.ndarray:
    """The metric's score on the three chain splits, averaged.
    The mean difference is averaged by its absolute size and the sigma ratio by its absolute
    logarithm, so a signed floor does not average to no difference.
    Both are recognized by identity, so a wrapped one is averaged as it is.
    """
    scores = np.array([metric(method, reference) for method, reference in splitChains(chains)])
    if metric is agreement.meanDifference:
        return np.abs(scores).mean(axis=0)
    if metric is agreement.sigmaRatio:
        # reported as a ratio of at least 1
        return np.exp(np.abs(np.log(scores)).mean(axis=0))
    return scores.mean(axis=0)  # (p,) or a float


def splitChains(chains: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """The three ways to split four chains two against two, as (method, reference) pairs."""
    if len(chains) != 4:
        raise ValueError(f'the chain splits take four chains, not {len(chains)}')
    splits = []
    for method_chains, reference_chains in _SPLITS:
        method = np.concatenate(chains[list(method_chains)])  # (2s, p)
        reference = np.concatenate(chains[list(reference_chains)])  # (2s, p)
        splits.append((method, reference))
    return tuple(splits)


# =====================================================================================
# the permutation null
# =====================================================================================


def permutationNull(
    statistic: TwoSampleStatistic,
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    permutations: int = 200,
) -> Comparison:
    """The statistic on the two samples, beside its null: the statistic on shuffles of their
    pooled draws, each split back at the first sample's size.
    The p-value counts only the upper tail, so it suits a statistic that grows with the
    difference (e.g. W1 or C2ST).
    """
    observed = statistic(a, b)
    pooled = np.concatenate([a, b])  # (s + s', p)
    null = np.empty((permutations, *np.shape(observed)))  # (permutations,) or (permutations, p)
    for permutation in range(permutations):
        shuffled = rng.permutation(pooled)  # (s + s', p)
        null[permutation] = statistic(shuffled[: len(a)], shuffled[len(a) :])
    return Comparison(statistic=observed, null=null)
