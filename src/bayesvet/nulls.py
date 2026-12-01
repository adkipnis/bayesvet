"""nulls.py defines a score's floor, the score a metric takes when both samples come from one
distribution.

pipeline:
---------
a reference's chains (4, s, p)
-> three splits of two chains against two, chain 0 in the method half    splitChains
"""

from __future__ import annotations

import numpy as np

# =====================================================================================
# the chain-split null
# =====================================================================================

# the chains of each split's method half and reference half
_SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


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
