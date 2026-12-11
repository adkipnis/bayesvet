"""logsumexp.py times the log-sum-exp on chunks, as `nll`, `elpd` and `loo` run it, against scipy's
`logsumexp`, as they called it before, and checks that both return the same numbers.
`elpd` shares the path of `nll`, so the study times `nll` and `loo`.

    uv run python experiments/efficiency/logsumexp.py

pipeline:
---------
time_grid        -> the time and peak memory of each arm of each function in each cell   logsumexp.jsonl
check_equality   -> the largest differences in the NLL, ELPD and k̂ on three kinds of data
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import efficiency
from scipy.special import logsumexp

from bayesvet import prediction
from bayesvet.prediction import likelihood

KINDS = ['exact', 'heavier tails', 'proposal']
SETUP = {**efficiency.SETUP, 'kinds': KINDS}

# =====================================================================================
# the arms
# =====================================================================================


def sum_by_scipy(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The log-sum-exp by scipy's `logsumexp`, as `likelihood` called it (commit 34401dd)."""
    scipy_weights = None if weights is None else weights[..., None]  # (..., s, 1)
    return logsumexp(values, axis=-2, b=scipy_weights)  # (..., k)


def nll_by_scipy(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    with mock.patch.object(likelihood, 'log_sum_exp', sum_by_scipy):
        return prediction.nll(log_likelihood, weights, pointwise=True)  # (b, n)


def nll_on_chunks(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    return prediction.nll(log_likelihood, weights, pointwise=True)  # (b, n)


def loo_by_scipy(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    with mock.patch.object(likelihood, 'log_sum_exp', sum_by_scipy):
        return prediction.loo(log_likelihood, weights, pointwise=True)


def loo_on_chunks(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    return prediction.loo(log_likelihood, weights, pointwise=True)


ARMS = {
    'nll': (nll_by_scipy, nll_on_chunks),
    'loo': (loo_by_scipy, loo_on_chunks),
}

# =====================================================================================
# the study
# =====================================================================================


def time_grid(records: efficiency.Records) -> None:
    """Times both arms of each function on every cell of the grid and measures each call's peak
    memory.
    """
    rng = np.random.default_rng(0)
    for draws in efficiency.DRAWS:
        for outcomes in efficiency.OUTCOMES:
            for kind in ('exact', 'proposal'):
                observed, mu, weights = efficiency.simulate(outcomes, draws, kind, rng)
                log_likelihood = efficiency.score_likelihood(observed, mu)  # (b, s, n)
                for function, (wrapper, own) in ARMS.items():
                    cell = {
                        'part': 'speed',
                        'function': function,
                        'draws': draws,
                        'outcomes': outcomes,
                        'weighted': weights is not None,
                        'input_gb': log_likelihood.nbytes / 1e9,
                    }
                    wrapper_seconds, expected = efficiency.time_call(
                        wrapper, log_likelihood, weights
                    )
                    wrapper_peak = efficiency.measure_peak(wrapper, log_likelihood, weights)
                    records.append(
                        {
                            **cell,
                            'arm': 'wrapper',
                            'seconds': wrapper_seconds,
                            'peak_gb': wrapper_peak,
                        }
                    )
                    own_seconds, actual = efficiency.time_call(own, log_likelihood, weights)
                    own_peak = efficiency.measure_peak(own, log_likelihood, weights)
                    records.append(
                        {
                            **cell,
                            'arm': 'own',
                            'seconds': own_seconds,
                            'peak_gb': own_peak,
                            'within_tolerance': _compare(expected, actual)[-1],
                        }
                    )
                    del expected, actual
                del log_likelihood


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms on 10 seeds of each kind of data at 500 outcomes and 1,000 draws. The
    outcomes with heavier tails give some outcomes a k̂ above 0.7.
    """
    for kind in KINDS:
        nll_gaps = []
        elpd_gaps = []
        khat_gaps = []
        all_within = True
        for seed in efficiency.SEEDS:
            observed, mu, weights = efficiency.simulate(
                500, 1_000, kind, np.random.default_rng(seed)
            )
            log_likelihood = efficiency.score_likelihood(observed, mu)  # (b, s, n)
            nll_gap, nll_within = _compare(
                nll_by_scipy(log_likelihood, weights), nll_on_chunks(log_likelihood, weights)
            )
            elpd_gap, khat_gap, loo_within = _compare(
                loo_by_scipy(log_likelihood, weights), loo_on_chunks(log_likelihood, weights)
            )
            nll_gaps += [nll_gap]
            elpd_gaps += [elpd_gap]
            khat_gaps += [khat_gap]
            all_within &= nll_within and loo_within
        records.append(
            {
                'part': 'equality',
                'data': kind,
                'nll_difference': max(nll_gaps),
                'elpd_difference': max(elpd_gaps),
                'khat_difference': max(khat_gaps),
                'within_tolerance': all_within,
            }
        )


def _compare(expected: np.ndarray | prediction.Loo, actual: np.ndarray | prediction.Loo) -> tuple:
    """The largest differences, the ELPD's and k̂'s for `loo`, and whether all lie within the
    tolerance.
    """
    if isinstance(expected, np.ndarray):
        return efficiency.measure_gap(expected, actual)
    elpd_gap, elpd_within = efficiency.measure_gap(expected.elpd, actual.elpd)
    khat_gap, khat_within = efficiency.measure_gap(expected.khat, actual.khat)
    return elpd_gap, khat_gap, elpd_within and khat_within


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('logsumexp', SETUP)
    time_grid(records)
    check_equality(records)
