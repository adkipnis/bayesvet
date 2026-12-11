"""psis.py times PSIS-LOO on chunks of outcomes, as `loo` runs it, against arviz-stats' loop over
the outcomes, as the previous `loo` called it, and checks that both return the same numbers.

    uv run python experiments/efficiency/psis.py

pipeline:
---------
time_grid        -> the time and peak memory of each arm in each cell       psis.jsonl
check_equality   -> the largest differences in ELPD and k̂ on three kinds of data
"""

from __future__ import annotations

import numpy as np
import efficiency
from arviz_stats.base import array_stats

from bayesvet import prediction
from bayesvet.prediction.likelihood import _find_present
from bayesvet.utils import normalize_weights

KINDS = ['exact', 'heavier tails', 'proposal']
SETUP = {**efficiency.SETUP, 'kinds': KINDS}

# =====================================================================================
# the arms
# =====================================================================================


def loo_by_arviz_stats(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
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


def score_by_loo(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    return prediction.loo(log_likelihood, weights, pointwise=True)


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
                log_likelihood = efficiency.score_likelihood(observed, mu)  # (b, s, n)
                cell = {
                    'part': 'speed',
                    'draws': draws,
                    'outcomes': outcomes,
                    'weighted': weights is not None,
                    'input_gb': log_likelihood.nbytes / 1e9,
                }
                wrapper_seconds, expected = efficiency.time_call(
                    loo_by_arviz_stats, log_likelihood, weights
                )
                wrapper_peak = efficiency.measure_peak(loo_by_arviz_stats, log_likelihood, weights)
                records.append(
                    {**cell, 'arm': 'wrapper', 'seconds': wrapper_seconds, 'peak_gb': wrapper_peak}
                )
                own_seconds, actual = efficiency.time_call(score_by_loo, log_likelihood, weights)
                own_peak = efficiency.measure_peak(score_by_loo, log_likelihood, weights)
                within = all(
                    efficiency.measure_gap(getattr(expected, field), getattr(actual, field))[1]
                    for field in ('elpd', 'khat')
                )
                records.append(
                    {
                        **cell,
                        'arm': 'own',
                        'seconds': own_seconds,
                        'peak_gb': own_peak,
                        'within_tolerance': within,
                    }
                )
                del log_likelihood, expected, actual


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
            observed, mu, weights = efficiency.simulate(
                500, 1_000, kind, np.random.default_rng(seed)
            )
            log_likelihood = efficiency.score_likelihood(observed, mu)  # (b, s, n)
            expected = loo_by_arviz_stats(log_likelihood, weights)
            actual = score_by_loo(log_likelihood, weights)
            elpd_gap, elpd_within = efficiency.measure_gap(expected.elpd, actual.elpd)
            khat_gap, khat_within = efficiency.measure_gap(expected.khat, actual.khat)
            elpd_gaps += [elpd_gap]
            khat_gaps += [khat_gap]
            khats += [expected.khat]
            all_within &= elpd_within and khat_within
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
    time_grid(records)
    check_equality(records)
