"""crps.py times the continuous ranked probability score (CRPS) on chunks of outcomes, a prototype,
against arviz-stats' loop over the outcomes, as `crps` calls it, and checks that both return the
same numbers.

    uv run python experiments/efficiency/crps.py

pipeline:
---------
time_grid        -> the time and peak memory of each arm in each cell       crps.jsonl
check_equality   -> the largest difference in the CRPS on three kinds of data
"""

from __future__ import annotations

import numpy as np
import efficiency

from bayesvet import prediction
from bayesvet.utils import normalize_weights, refuse_invalid, split_chunks

# counts are the exact draws and outcomes rounded to integers, which tie with each other
KINDS = ['exact', 'proposal', 'counts']
SETUP = {**efficiency.SETUP, 'kinds': KINDS}

# =====================================================================================
# the arms
# =====================================================================================


def score_by_arviz_stats(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    return prediction.crps(draws, outcomes, weights, pointwise=True)  # (b, n)


def score_on_chunks(
    draws: np.ndarray, outcomes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """The pointwise CRPS by the steps of arviz-stats' `loo_score` on chunks of outcomes, the
    prototype that missed the bar.
    """
    refuse_invalid(draws, outcomes)
    normalized = normalize_weights(weights, draws.shape[:-1])  # (b, s)
    # the CRPS runs on the present outcomes alone, one row of s draws each
    datasets, positions = np.nonzero(~np.isnan(outcomes))  # (present outcomes,)
    observed = outcomes[datasets, positions]  # (present outcomes,)
    present_scores = np.empty(len(datasets))  # (present outcomes,)
    for chunk in split_chunks(len(datasets), draws.shape[1]):
        rows = draws[datasets[chunk], :, positions[chunk]]  # (chunk, s)
        row_weights = normalized[datasets[chunk]]  # (chunk, s)
        present_scores[chunk] = score_rows(rows, observed[chunk], row_weights)
    scores = np.full(outcomes.shape, np.nan)  # (b, n)
    scores[datasets, positions] = present_scores
    return scores  # (b, n)


def score_rows(rows: np.ndarray, outcomes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns the CRPS of each row of a chunk, from its draws, its outcome and the normalized
    weights of its draws.
    """
    # E|X - y| - E|X - X'|/2 of the weighted draws
    errors = np.sum(weights * np.abs(rows - outcomes[:, None]), axis=1)  # (chunk,)
    means = np.sum(weights * rows, axis=1)  # (chunk,)
    # over the sorted draws, E|X - X'|/2 = 2 Σ w_i x_i F_i - Σ w_i x_i, with F_i the weight below
    # draw i plus half its own; tied draws give the same sum in either order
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


def time_grid(records: efficiency.Records) -> None:
    """Times both arms on every cell of the grid and measures each call's peak memory."""
    rng = np.random.default_rng(0)
    for draws in efficiency.DRAWS:
        for outcomes in efficiency.OUTCOMES:
            for kind in ('exact', 'proposal'):
                observed, mu, weights = efficiency.simulate(outcomes, draws, kind, rng)
                predictive = efficiency.predict(mu, outcomes, rng)  # (b, s, n)
                cell = {
                    'part': 'speed',
                    'draws': draws,
                    'outcomes': outcomes,
                    'weighted': weights is not None,
                    'input_gb': predictive.nbytes / 1e9,
                }
                arguments = (predictive, observed, weights)
                wrapper_seconds, expected = efficiency.time_call(score_by_arviz_stats, *arguments)
                wrapper_peak = efficiency.measure_peak(score_by_arviz_stats, *arguments)
                records.append(
                    {**cell, 'arm': 'wrapper', 'seconds': wrapper_seconds, 'peak_gb': wrapper_peak}
                )
                own_seconds, actual = efficiency.time_call(score_on_chunks, *arguments)
                own_peak = efficiency.measure_peak(score_on_chunks, *arguments)
                records.append(
                    {
                        **cell,
                        'arm': 'own',
                        'seconds': own_seconds,
                        'peak_gb': own_peak,
                        'within_tolerance': efficiency.measure_gap(expected, actual)[1],
                    }
                )
                del predictive, arguments, expected, actual


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 500 outcomes and 1,000 draws."""
    for kind in KINDS:
        gaps = []
        all_within = True
        for seed in efficiency.SEEDS:
            rng = np.random.default_rng(seed)
            simulated = 'exact' if kind == 'counts' else kind
            observed, mu, weights = efficiency.simulate(500, 1_000, simulated, rng)
            predictive = efficiency.predict(mu, 500, rng)  # (b, s, n)
            if kind == 'counts':
                observed = np.round(observed)  # (b, n)
                predictive = np.round(predictive)  # (b, s, n)
            expected = score_by_arviz_stats(predictive, observed, weights)  # (b, n)
            actual = score_on_chunks(predictive, observed, weights)  # (b, n)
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
    time_grid(records)
    check_equality(records)
