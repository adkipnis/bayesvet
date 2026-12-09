"""stored.py stores the numbers that release 0.1.0 returns on the samples of c2st.npz:
each metric per parameter, its chain-split null on the reference cut into four chains,
and its permutation null.

It runs once, from the repository root at the release commit:
    uv run python tests/fixtures/stored.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bayesvet import agreement, nulls

# the permutation null's generator
SEED = 1

if __name__ == '__main__':
    samples = np.load(Path(__file__).with_name('c2st.npz'))
    candidate, reference = samples['candidate'], samples['reference']
    chains = reference.reshape(4, 125, 3)  # (4, s'/4, p)
    numbers = {}
    for metric in (agreement.mean_difference, agreement.sigma_ratio, agreement.wasserstein):
        name = metric.__name__
        comparison = nulls.permutation_null(
            metric, candidate, reference, np.random.default_rng(SEED)
        )
        numbers |= {
            name: metric(candidate, reference),
            f'{name}_chain_split_null': nulls.chain_split_null(metric, chains),
            f'{name}_permutation_null': comparison.null,
            f'{name}_p_value': comparison.p_value,
        }
    np.savez(Path(__file__).with_suffix('.npz'), seed=SEED, **numbers)
