"""psis.py measures PSIS-LOO on chunks of outcomes, as `loo` runs it, against arviz-stats' loop over
the outcomes, as the previous `loo` called it, and checks that both return the same numbers.

    uv run python experiments/efficiency/psis.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell       psis.jsonl
check_equality   -> the largest differences in ELPD and k̂ on three kinds of data
"""

from __future__ import annotations

import efficiency
import numpy as np
from arviz_stats.base import array_stats

from bayesvet import prediction
from bayesvet.utils import normalize_weights

KINDS = ['exact', 'heavier tails', 'proposal']
SETUP = {**efficiency.SETUP, 'kinds': KINDS}

# =====================================================================================
# the arms
# =====================================================================================


def score_by_arviz_stats(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    """The pointwise ELPD and k̂ of the previous `loo`, which gathered the present outcomes as
    rows and called arviz-stats' loop over them (commit 8d9a971).
    """
    present = _find_present(log_likelihood)  # (b, n)
    datasets, outcomes = np.nonzero(present)  # (present outcomes,)
    rows = log_likelihood[datasets, :, outcomes]  # (present outcomes, s)
    normalized = normalize_weights(weights, log_likelihood.shape[:-1])[datasets]
    positive = normalized > 0  # (present outcomes, s)
    if np.any((rows == -np.inf) & positive):
        raise ValueError('a log-likelihood of a draw of positive weight is -inf')
    if weights is None:
        scores, khats, _ = array_stats.loo(rows, chain_axis=None, draw_axis=-1)
    else:
        log_targets = np.log(normalized, out=np.full(rows.shape, -np.inf), where=positive)
        log_proposals = np.zeros_like(rows)  # (present outcomes, s)
        finite_rows = np.where(positive, rows, 0.0)  # (present outcomes, s)
        scores, khats, _ = array_stats.loo_approximate_posterior(
            finite_rows, log_targets, log_proposals, chain_axis=None, draw_axis=-1
        )  # (present outcomes,)
    elpd = np.full(present.shape, np.nan)  # (b, n)
    elpd[datasets, outcomes] = scores
    khat = np.full(present.shape, np.nan)  # (b, n)
    khat[datasets, outcomes] = np.where(np.isnan(khats), np.inf, khats)
    return prediction.Loo(nll=-elpd, elpd=elpd, khat=khat)


def _find_present(log_likelihood: np.ndarray) -> np.ndarray:
    """Returns which outcomes are present, and raises if a log-likelihood is NaN in only some
    draws or +inf, since a failed model yields no score.
    """
    nan = np.isnan(log_likelihood)  # (b, s, n)
    absent = nan.all(axis=1)  # (b, n)
    if np.any(nan.any(axis=1) & ~absent):
        raise ValueError('a log-likelihood is NaN in only some draws')
    if np.any(log_likelihood == np.inf):
        raise ValueError('a log-likelihood is +inf')
    return ~absent  # (b, n)


def score_on_chunks(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    return prediction.loo(log_likelihood, weights, pointwise=True)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms on every cell of the grid."""
    for cell, arguments in efficiency.iterate_cells(build=efficiency.build_log_likelihood):
        efficiency.measure_arms(
            records,
            cell,
            arguments,
            wrapper=score_by_arviz_stats,
            own=score_on_chunks,
            compare=efficiency.measure_loo_gaps,
        )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 500 outcomes and 1,000 draws. The
    outcomes with heavier tails give some outcomes a k̂ above 0.7.
    """
    for kind in KINDS:
        elpd_gaps = []
        khat_gaps = []
        khats = []
        all_within = True
        for seed in efficiency.SEEDS:
            arguments = efficiency.simulate_seed(kind, seed, build=efficiency.build_log_likelihood)
            expected = score_by_arviz_stats(*arguments)
            actual = score_on_chunks(*arguments)
            elpd_gap, khat_gap, within = efficiency.measure_loo_gaps(expected, actual)
            elpd_gaps += [elpd_gap]
            khat_gaps += [khat_gap]
            khats += [expected.khat]
            all_within &= within
        pooled = np.concatenate(khats, axis=None)  # (seeds · b · n,)
        records.append(
            {
                'part': 'equality',
                'data': kind,
                'khat_above_0.7': float(np.mean(pooled > 0.7)),
                'largest_khat': float(np.max(pooled)),
                'elpd_difference': max(elpd_gaps),
                'khat_difference': max(khat_gaps),
                'within_tolerance': all_within,
            }
        )


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('psis', SETUP)
    measure_grid(records)
    check_equality(records)
