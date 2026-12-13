"""logsumexp.py measures the log-sum-exp on chunks, as `nll`, `elpd` and `loo` run it, against
scipy's `logsumexp`, as they called it before, and checks that both return the same numbers.
`elpd` shares the path of `nll`, so the study measures `nll` and `loo`.

    uv run python experiments/efficiency/logsumexp.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm of each function in each cell   logsumexp.jsonl
check_equality   -> the largest differences in the NLL, ELPD and k̂ on three kinds of data
"""

from __future__ import annotations

from unittest import mock

import efficiency
import numpy as np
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


def score_nll_by_scipy(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    with mock.patch.object(likelihood, '_log_sum_exp', sum_by_scipy):
        return prediction.nll(log_likelihood, weights, pointwise=True)  # (b, n)


def score_nll_on_chunks(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    return prediction.nll(log_likelihood, weights, pointwise=True)  # (b, n)


def score_loo_by_scipy(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    with mock.patch.object(likelihood, '_log_sum_exp', sum_by_scipy):
        return prediction.loo(log_likelihood, weights, pointwise=True)


def score_loo_on_chunks(log_likelihood: np.ndarray, weights: np.ndarray | None) -> prediction.Loo:
    return prediction.loo(log_likelihood, weights, pointwise=True)


# each function's arms and the comparison of their results
ARMS = {
    'nll': (score_nll_by_scipy, score_nll_on_chunks, efficiency.measure_gap),
    'loo': (score_loo_by_scipy, score_loo_on_chunks, efficiency.measure_loo_gaps),
}

# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms of each function on every cell of the grid."""
    for cell, arguments in efficiency.iterate_cells(build=efficiency.build_log_likelihood):
        for function, (wrapper, own, compare) in ARMS.items():
            function_cell = {**cell, 'function': function}
            efficiency.measure_arms(
                records, function_cell, arguments, wrapper=wrapper, own=own, compare=compare
            )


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
            arguments = efficiency.simulate_seed(kind, seed, build=efficiency.build_log_likelihood)
            nll_gap, nll_within = efficiency.measure_gap(
                score_nll_by_scipy(*arguments), score_nll_on_chunks(*arguments)
            )
            elpd_gap, khat_gap, loo_within = efficiency.measure_loo_gaps(
                score_loo_by_scipy(*arguments), score_loo_on_chunks(*arguments)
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


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('logsumexp', SETUP)
    measure_grid(records)
    check_equality(records)
