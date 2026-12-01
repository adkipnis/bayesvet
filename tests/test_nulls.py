"""The nulls module's seams: the chain splits, the chain-split null,
the permutation null and its comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

from bayesvet import nulls

# four chains of two draws of one parameter, chain c drawing 10c and then 10c + 1
INDEXED_CHAINS = np.array([[[0.0], [1.0]], [[10.0], [11.0]], [[20.0], [21.0]], [[30.0], [31.0]]])


def _listed(splits: tuple[tuple[np.ndarray, np.ndarray], ...]) -> list[tuple[list, list]]:
    """Each split's method and reference half as nested lists."""
    return [(method.tolist(), reference.tolist()) for method, reference in splits]


def test_four_chains_split_three_ways_with_chain_0_always_in_the_method_half() -> None:
    """Each half stacks its chains in index order and their draws in order,
    since C2ST's forest and folds read the rows by position.
    """
    splits = nulls.splitChains(INDEXED_CHAINS)
    assert _listed(splits) == [
        ([[0.0], [1.0], [10.0], [11.0]], [[20.0], [21.0], [30.0], [31.0]]),
        ([[0.0], [1.0], [20.0], [21.0]], [[10.0], [11.0], [30.0], [31.0]]),
        ([[0.0], [1.0], [30.0], [31.0]], [[10.0], [11.0], [20.0], [21.0]]),
    ]


@pytest.mark.parametrize('count', [pytest.param(3, id='three'), pytest.param(5, id='five')])
def test_the_splits_refuse_another_count_of_chains_than_four(count: int) -> None:
    """Three chains cannot split two against two, and a fifth would be left out unnoticed."""
    chains = np.zeros((count, 2, 1))  # (c, s, p)
    with pytest.raises(ValueError, match='four chains'):
        nulls.splitChains(chains)
