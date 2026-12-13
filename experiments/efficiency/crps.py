"""crps.py measures the continuous ranked probability score (CRPS) on chunks of outcomes, a
prototype, against arviz-stats' loop over the outcomes, as `crps` calls it, and checks that both
return the same numbers.

    uv run python experiments/efficiency/crps.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell       crps.jsonl
check_equality   -> the largest difference in the CRPS on three kinds of data
"""

from __future__ import annotations

import efficiency
import numpy as np

from bayesvet import prediction
from bayesvet.utils import normalize_weights, refuse_invalid, split_chunks

KINDS = ['exact', 'proposal', 'counts']
SETUP = {**efficiency.SETUP, 'kinds': KINDS}

# =====================================================================================
# the arms
# =====================================================================================


def score_by_arviz_stats(
    replications: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    return prediction.crps(replications, outcomes, weights, pointwise=True)  # (b, n)


def score_on_chunks(
    replications: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """The pointwise CRPS by the steps of arviz-stats' `loo_score` on chunks of outcomes, the
    prototype that missed the bar.
    """
    refuse_invalid(replications, outcomes)
    normalized = normalize_weights(weights, replications.shape[:-1])  # (b, s)
    # the CRPS runs on the present outcomes alone, one row of s replications each
    datasets, positions = np.nonzero(~np.isnan(outcomes))  # (present outcomes,)
    observed = outcomes[datasets, positions]  # (present outcomes,)
    present_scores = np.empty(len(datasets))  # (present outcomes,)
    for chunk in split_chunks(len(datasets), replications.shape[1]):
        rows = replications[datasets[chunk], :, positions[chunk]]  # (chunk, s)
        row_weights = normalized[datasets[chunk]]  # (chunk, s)
        present_scores[chunk] = score_rows(rows, observed[chunk], row_weights)
    scores = np.full(outcomes.shape, np.nan)  # (b, n)
    scores[datasets, positions] = present_scores
    return scores  # (b, n)


def score_rows(rows: np.ndarray, outcomes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns the CRPS of each row of a chunk, from its replications, its outcome and the
    normalized weights of its replications.
    """
    # E|X - y| - E|X - X'|/2 of the weighted replications
    errors = np.sum(weights * np.abs(rows - outcomes[:, None]), axis=1)  # (chunk,)
    means = np.sum(weights * rows, axis=1)  # (chunk,)
    # over the sorted replications, E|X - X'|/2 = 2 Σ w_i x_i F_i - Σ w_i x_i, with F_i the weight
    # below replication i plus half its own; tied replications give the same sum in either order
    order = np.argsort(rows, axis=1)  # (chunk, s)
    sorted_rows = np.take_along_axis(rows, order, axis=1)  # (chunk, s)
    sorted_weights = np.take_along_axis(weights, order, axis=1)  # (chunk, s)
    below = np.cumsum(sorted_weights, axis=1) - sorted_weights  # (chunk, s)
    midpoints = below + sorted_weights / 2  # (chunk, s)
    moments = np.sum(sorted_weights * sorted_rows * midpoints, axis=1)  # (chunk,)
    return errors + means - 2 * moments  # (chunk,)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms on every cell of the grid."""
    for cell, arguments in efficiency.iterate_cells(build=efficiency.build_replications):
        efficiency.measure_arms(
            records,
            cell,
            arguments,
            wrapper=score_by_arviz_stats,
            own=score_on_chunks,
            compare=efficiency.measure_gap,
        )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 500 outcomes and 1,000 draws."""
    for kind in KINDS:
        gaps = []
        all_within = True
        for seed in efficiency.SEEDS:
            arguments = efficiency.simulate_seed(kind, seed, build=efficiency.build_replications)
            expected = score_by_arviz_stats(*arguments)  # (b, n)
            actual = score_on_chunks(*arguments)  # (b, n)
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
    records = efficiency.Records('crps', SETUP)
    measure_grid(records)
    check_equality(records)
