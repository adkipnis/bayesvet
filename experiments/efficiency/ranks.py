"""ranks.py measures the fractional ranks, counted in one byte per draw on chunks of datasets,
against the ranks as the mean of a float array of shares of the draws' size, and checks that
both return the same numbers.

    uv run python experiments/efficiency/ranks.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell   ranks.jsonl
check_equality   -> the largest difference on four kinds of data
"""

from __future__ import annotations

import efficiency
import numpy as np

from bayesvet.correctness import calibration
from bayesvet.utils import mask_absent, measure_mean, refuse_invalid

KINDS = ['exact', 'weighted', 'tied', 'absent']
SETUP = {**efficiency.SETUP, **efficiency.POSTERIOR_SETUP, 'kinds': KINDS}

# =====================================================================================
# the wrapper arm
# =====================================================================================
# copied from efficiency at e7ac655, the ranks on top of the moments


def fractional_ranks_with_shares(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    refuse_invalid(draws, ground_truth)
    gt = ground_truth[:, None, :]  # (b, 1, p)
    shares = (draws == gt) / 2  # ties count as half
    shares += draws < gt  # (b, s, p)
    ranks = measure_mean(shares, weights)  # (b, p)
    return mask_absent(ranks, ground_truth)  # (b, p)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms on every cell of the grid of parameters."""
    for cell, posteriors in efficiency.iterate_posteriors():
        efficiency.measure_arms(
            records,
            {**cell, 'score': 'fractional_ranks'},
            [posteriors.draws, posteriors.ground_truth, posteriors.weights],
            wrapper=fractional_ranks_with_shares,
            own=calibration.fractional_ranks,
            compare=efficiency.measure_gap,
        )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 7 parameters and 1,000 draws."""
    for kind in KINDS:
        gaps = []
        all_within = True
        for seed in efficiency.SEEDS:
            rng = np.random.default_rng(seed)
            posteriors = efficiency.simulate_posteriors(7, 1_000, kind, rng)
            arguments = [posteriors.draws, posteriors.ground_truth, posteriors.weights]
            gap, within = efficiency.measure_gap(
                fractional_ranks_with_shares(*arguments), calibration.fractional_ranks(*arguments)
            )
            gaps += [gap]
            all_within &= within
        records.append(
            {
                'part': 'equality',
                'data': kind,
                'score': 'fractional_ranks',
                'difference': max(gaps),
                'within_tolerance': all_within,
            }
        )


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('ranks', SETUP)
    measure_grid(records)
    check_equality(records)
