"""pit.py measures the probability integral transform (PIT) on chunks of outcomes, as `pit` runs it,
against arviz-stats' `loo_pit`, as the previous `pit` called it, and checks that both return the
same numbers. The PIT's cost is the memory of `loo_pit`, which holds several arrays of the input's
size.

    uv run python experiments/efficiency/pit.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell       pit.jsonl
check_equality   -> the largest difference in the PIT on three kinds of data
"""

from __future__ import annotations

import efficiency
import numpy as np
from arviz_stats.base import array_stats

from bayesvet import prediction
from bayesvet.utils import mask_absent, normalize_weights, refuse_invalid

# counts tie with their draws, so that the uniforms that break ties enter
KINDS = ['exact', 'proposal', 'counts']
# both arms draw the uniforms from one seed
TIES_SEED = 0
SETUP = {**efficiency.SETUP, 'kinds': KINDS, 'ties_seed': TIES_SEED}

# =====================================================================================
# the arms
# =====================================================================================


def pit_by_arviz_stats(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """The PIT of the previous `pit`, which called arviz-stats' `loo_pit` (commit 34401dd)."""
    refuse_invalid(draws, outcomes)
    b, s, n = draws.shape
    rows = np.moveaxis(draws, 1, -1)  # (b, n, s)
    if weights is None:
        log_weights = np.zeros((b, s))  # (b, s)
    else:
        normalized = normalize_weights(weights, (b, s))  # (b, s)
        log_weights = np.log(normalized, out=np.full((b, s), -np.inf), where=normalized > 0)
    log_weights = np.broadcast_to(log_weights[:, None, :], (b, n, s))  # (b, n, s)
    rng = np.random.default_rng(TIES_SEED)
    pits = array_stats.loo_pit(
        rows, outcomes, log_weights, chain_axis=None, draw_axis=-1, random_state=rng
    )  # (b, n)
    return mask_absent(pits, outcomes)  # (b, n)


def pit_on_chunks(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    rng = np.random.default_rng(TIES_SEED)
    return prediction.pit(draws, outcomes, rng, weights)  # (b, n)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms on every cell of the grid."""
    for cell, arguments in efficiency.iterate_cells(efficiency.build_predictions):
        efficiency.measure_arms(
            records, cell, pit_by_arviz_stats, pit_on_chunks, arguments, efficiency.measure_gap
        )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 500 outcomes and 1,000 draws."""
    for kind in KINDS:
        gaps = []
        all_within = True
        for seed in efficiency.SEEDS:
            arguments = efficiency.simulate_seed(kind, seed, efficiency.build_predictions)
            expected = pit_by_arviz_stats(*arguments)  # (b, n)
            actual = pit_on_chunks(*arguments)  # (b, n)
            gap, within = efficiency.measure_gap(expected, actual)
            gaps += [gap]
            all_within &= within
        records.append(
            {
                'part': 'equality',
                'data': kind,
                'difference': max(gaps),
                'within_tolerance': all_within,
            }
        )


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('pit', SETUP)
    measure_grid(records)
    check_equality(records)
