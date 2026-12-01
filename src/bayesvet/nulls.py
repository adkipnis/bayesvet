"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

pipeline:
---------
a reference's chains (4, s, p)
-> three splits of two chains against two, chain 0 in the method half    splitChains
-> a metric on each split, averaged, the signed ones by their size       chainSplitNull
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from bayesvet import agreement

# =====================================================================================
# the chain-split null
# =====================================================================================

# the chains of each split's method half and reference half
_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def chainSplitNull(
    metric: Callable[[np.ndarray, np.ndarray], float | np.ndarray], chains: np.ndarray
) -> float | np.ndarray:
    """The metric's score on the three chain splits, averaged.
    The mean difference is averaged by its absolute size and the sigma ratio by its absolute
    logarithm, so a signed floor does not average to no difference.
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
        method = np.concatenate([chains[chain] for chain in method_chains])  # (2s, p)
        reference = np.concatenate([chains[chain] for chain in reference_chains])  # (2s, p)
        splits.append((method, reference))
    return tuple(splits)
