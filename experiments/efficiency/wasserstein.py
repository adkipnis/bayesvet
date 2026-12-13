"""wasserstein.py measures W1, the Wasserstein-1 distance, as the area between the quantile
functions of both samples, sorted once over all parameters, against W1 through scipy's
`wasserstein_distance`, and checks that both return the same numbers. Scipy sorts both samples
and their pool anew for each parameter, in a call of its own.

    uv run python experiments/efficiency/wasserstein.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell   wasserstein.jsonl
check_equality   -> the largest difference on exact and tied draws, at equal and unequal sizes
"""

from __future__ import annotations

from typing import Literal

import efficiency
import numpy as np
from scipy.stats import wasserstein_distance

from bayesvet.agreement import marginals
from bayesvet.utils import measure_mean, measure_moments

KINDS = ['exact', 'tied']
# the candidate's 1,000 draws against the reference's 4,000 or its first 1,000
SIZES = ['unequal', 'equal']
SETUP = {**efficiency.SETUP, **efficiency.POSTERIOR_SETUP, 'kinds': KINDS, 'sizes': SIZES}

# =====================================================================================
# the wrapper arm
# =====================================================================================
# copied from efficiency at e7ac655, W1 through scipy on top of the moments


def wasserstein_with_scipy(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # the mean refuses a non-finite draw of the candidate
    measure_mean(candidate)
    _, reference_sds = measure_moments(reference)  # (p,)
    # one distance per parameter, between the columns of the two samples
    distances = [wasserstein_distance(c, r) for c, r in zip(candidate.T, reference.T, strict=True)]
    return np.array(distances) / reference_sds  # (p,)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms on the first problem of every unweighted cell of the grid of
    parameters, since W1 takes no weights.
    """
    for cell, posteriors in efficiency.iterate_posteriors():
        if cell['weighted']:
            continue
        efficiency.measure_arms(
            records,
            {**cell, 'score': 'wasserstein'},
            [posteriors.draws[0], posteriors.reference[0]],
            wrapper=wasserstein_with_scipy,
            own=marginals.wasserstein,
            compare=efficiency.measure_gap,
        )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data and each pair of sizes at 7
    parameters and 1,000 draws.
    """
    for kind in KINDS:
        for sizes in SIZES:
            gaps = []
            all_within = True
            for seed in efficiency.SEEDS:
                rng = np.random.default_rng(seed)
                posteriors = efficiency.simulate_posteriors(7, 1_000, kind, rng)
                arguments = _arrange_samples(posteriors, sizes)
                gap, within = efficiency.measure_gap(
                    wasserstein_with_scipy(*arguments), marginals.wasserstein(*arguments)
                )
                gaps += [gap]
                all_within &= within
            records.append(
                {
                    'part': 'equality',
                    'data': kind,
                    'sizes': sizes,
                    'score': 'wasserstein',
                    'difference': max(gaps),
                    'within_tolerance': all_within,
                }
            )


def _arrange_samples(
    posteriors: efficiency.Posteriors, sizes: Literal['unequal', 'equal']
) -> list[np.ndarray]:
    """The first problem's candidate and its reference, cut to the candidate's size if `sizes`
    is equal.
    """
    candidate = posteriors.draws[0]  # (s, p)
    reference = posteriors.reference[0]  # (s', p)
    if sizes == 'equal':
        reference = reference[: len(candidate)]  # (s, p)
    return [candidate, reference]


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('wasserstein', SETUP)
    measure_grid(records)
    check_equality(records)
