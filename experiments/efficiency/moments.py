"""moments.py measures the scores of correctness and agreement that read the mean and the standard
deviation (SD) of each posterior, as they run on one pass over chunks of datasets, against the
same scores in release 0.3.0, and checks that both return the same numbers. The released scores
pass over the draws several times: twice to refuse a non-finite draw, once for the mean and once
more for the mean inside the SD, whose deviations take an array of the draws' size.
It also checks that the prediction scores that share the refusal keep their numbers and speed.

    uv run python experiments/efficiency/moments.py

pipeline:
---------
measure_grid         -> the time and peak memory of each arm on each score and cell   moments.jsonl
measure_prediction   -> the same for prediction's means, CRPS and PIT on its own grid
check_equality       -> the largest difference in each score on four kinds of data
"""

from __future__ import annotations

from typing import Literal

import efficiency
import numpy as np
from arviz_stats.base import array_stats
from sklearn.metrics import root_mean_squared_error

from bayesvet import prediction
from bayesvet.agreement import marginals
from bayesvet.correctness import recovery
from bayesvet.prediction.means import _score_with_sklearn
from bayesvet.utils import (
    average_present,
    correlate,
    log_normalize_weights,
    mask_absent,
    normalize_weights,
    split_chunks,
)

KINDS = ['exact', 'weighted', 'tied', 'absent']
# the PIT's arms draw the uniforms that break ties from one seed
TIES_SEED = 0
SETUP = {**efficiency.SETUP, **efficiency.POSTERIOR_SETUP, 'kinds': KINDS, 'ties_seed': TIES_SEED}
# of every score's arguments, the prior variance that the contraction reads
PRIOR_VARIANCE = 1.0

Score = Literal[
    'bias',
    'rmse',
    'nrmse',
    'correlation',
    'z_score',
    'contraction',
    'mean_difference',
    'sigma_ratio',
    'agreement_correlation',
]

# =====================================================================================
# the wrapper arm: the helpers of release 0.3.0
# =====================================================================================
# copied from main at 01d228e, the helpers that the moments replace


def measure_mean(draws: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        return draws.mean(axis=-2)  # (..., p)
    normalized = normalize_weights(weights, draws.shape[:-1])  # (..., s)
    return np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)


def measure_sd(draws: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        if draws.shape[-2] == 1:
            raise ValueError('each posterior holds one draw, which leaves no SD')
        return draws.std(axis=-2, ddof=1)  # (..., p)
    normalized = normalize_weights(weights, draws.shape[:-1])  # (..., s)
    means = np.einsum('...s,...sp->...p', normalized, draws)  # (..., p)
    deviations = draws - means[..., None, :]  # (..., s, p)
    squares = np.square(deviations, out=deviations)  # (..., s, p)
    sums_of_squares = np.einsum('...s,...sp->...p', normalized, squares)  # (..., p)
    corrections = 1 - np.sum(normalized**2, axis=-1)  # (...,)
    variances = sums_of_squares / corrections[..., None]  # (..., p)
    return np.sqrt(variances)  # (..., p)


def refuse_invalid(draws: np.ndarray, ground_truth: np.ndarray) -> None:
    finite = np.isfinite(draws.max(axis=1)) & np.isfinite(draws.min(axis=1))  # (b, p)
    if not np.all(finite | np.isnan(ground_truth)):
        raise ValueError('a draw of a present parameter or outcome is not finite')
    if np.any(np.isinf(ground_truth)):
        raise ValueError('a ground truth or outcome is infinite')


def refuse_non_finite(
    candidate: np.ndarray, reference: np.ndarray, absent: np.ndarray | bool = False
) -> None:
    for name, sample in (('candidate', candidate), ('reference', reference)):
        finite = np.isfinite(sample).all(axis=-2)  # (p,) or (b, p)
        if not np.all(finite | absent):
            raise ValueError(f'a draw of the {name} is not finite')


# =====================================================================================
# the wrapper arm: the scores of release 0.3.0
# =====================================================================================


def measure_errors(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    refuse_invalid(draws, ground_truth)
    return measure_mean(draws, weights) - ground_truth  # (b, p)


def recovery_bias(draws, ground_truth, weights=None) -> np.ndarray:
    errors = measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.nanmean(errors, axis=0)  # (p,)


def recovery_rmse(draws, ground_truth, weights=None) -> np.ndarray:
    errors = measure_errors(draws, ground_truth, weights)  # (b, p)
    return np.sqrt(np.nanmean(errors**2, axis=0))  # (p,)


def recovery_nrmse(draws, ground_truth, weights=None) -> np.ndarray:
    root_mean_square = recovery_rmse(draws, ground_truth, weights)  # (p,)
    truth_sds = np.nanstd(ground_truth, axis=0, ddof=1)  # (p,)
    return root_mean_square / truth_sds  # (p,)


def recovery_correlation(draws, ground_truth, weights=None) -> np.ndarray:
    refuse_invalid(draws, ground_truth)
    means = measure_mean(draws, weights)  # (b, p)
    return correlate(means, ground_truth)  # (p,)


def recovery_z_score(draws, ground_truth, weights=None) -> np.ndarray:
    errors = measure_errors(draws, ground_truth, weights)  # (b, p)
    return errors / measure_sd(draws, weights)  # (b, p)


def recovery_contraction(draws, ground_truth, prior_variances, weights=None) -> np.ndarray:
    refuse_invalid(draws, ground_truth)
    valid = np.isfinite(prior_variances) & (prior_variances > 0)  # (b, p)
    if not np.all(valid | np.isnan(ground_truth)):
        raise ValueError('a prior variance of a present parameter is not positive and finite')
    variances = measure_sd(draws, weights) ** 2  # (b, p)
    contractions = 1 - variances / prior_variances  # (b, p)
    return mask_absent(contractions, ground_truth)  # (b, p)


def marginals_mean_difference(candidate, reference) -> np.ndarray:
    refuse_non_finite(candidate, reference)
    difference = measure_mean(candidate) - measure_mean(reference)  # (p,)
    return difference / measure_sd(reference)  # (p,)


def marginals_sigma_ratio(candidate, reference) -> np.ndarray:
    refuse_non_finite(candidate, reference)
    return measure_sd(candidate) / measure_sd(reference)  # (p,)


def marginals_correlation(candidate, reference, weights=None) -> np.ndarray:
    absent = np.all(np.isnan(reference), axis=1)  # (b, p)
    refuse_non_finite(candidate, reference, absent)
    candidate_means = measure_mean(candidate, weights)  # (b, p)
    reference_means = measure_mean(reference)  # (b, p), NaN where absent
    return correlate(candidate_means, reference_means)  # (p,)


def means_rmse(draws, outcomes, weights=None) -> np.ndarray:
    refuse_invalid(draws, outcomes)
    means = measure_mean(draws, weights)  # (b, n)
    return _score_with_sklearn(means, outcomes, metric=root_mean_squared_error)  # (b,)


def draws_crps(replications, outcomes, weights=None) -> np.ndarray:
    refuse_invalid(replications, outcomes)
    log_weights = log_normalize_weights(weights, replications.shape[:-1])  # (b, s)
    outcome_log_weights = np.broadcast_to(log_weights[..., None], replications.shape)  # (b, s, n)
    scores = -array_stats.loo_score(
        replications, outcomes, outcome_log_weights, chain_axis=None, draw_axis=-2
    )  # (b, n)
    scores = mask_absent(scores, outcomes)  # (b, n)
    return average_present(scores)  # (b,)


def draws_pit(replications, outcomes, weights=None) -> np.ndarray:
    rng = np.random.default_rng(TIES_SEED)
    refuse_invalid(replications, outcomes)
    b, s, n = replications.shape
    normalized = normalize_weights(weights, (b, s))  # (b, s)
    below = np.empty((b, n))
    tied = np.empty((b, n))
    for dataset in range(b):
        column = normalized[dataset, :, None]  # (s, 1)
        for chunk in split_chunks(n, s):
            block = replications[dataset, :, chunk]  # (s, chunk)
            observed = outcomes[dataset, chunk]  # (chunk,)
            below[dataset, chunk] = np.sum(column * (block < observed), axis=0)  # (chunk,)
            tied[dataset, chunk] = np.sum(column * (block == observed), axis=0)  # (chunk,)
    pits = below + rng.uniform(size=(b, n)) * tied  # (b, n)
    return mask_absent(pits, outcomes)  # (b, n)


# =====================================================================================
# the own arm and each score's arguments
# =====================================================================================


def score_pit(replications, outcomes, weights=None) -> np.ndarray:
    rng = np.random.default_rng(TIES_SEED)
    return prediction.pit(replications, outcomes, rng, weights)  # (b, n)


WRAPPERS = {
    'bias': recovery_bias,
    'rmse': recovery_rmse,
    'nrmse': recovery_nrmse,
    'correlation': recovery_correlation,
    'z_score': recovery_z_score,
    'contraction': recovery_contraction,
    'mean_difference': marginals_mean_difference,
    'sigma_ratio': marginals_sigma_ratio,
    'agreement_correlation': marginals_correlation,
}
OWN = {
    'bias': recovery.bias,
    'rmse': recovery.rmse,
    'nrmse': recovery.nrmse,
    'correlation': recovery.correlation,
    'z_score': recovery.z_score,
    'contraction': recovery.contraction,
    'mean_difference': marginals.mean_difference,
    'sigma_ratio': marginals.sigma_ratio,
    'agreement_correlation': marginals.correlation,
}
# prediction's scores whose refusal changes, each with its wrapper and own arm
PREDICTION = {
    'means': (means_rmse, prediction.rmse),
    'crps': (draws_crps, prediction.crps),
    'pit': (draws_pit, score_pit),
}


def arrange(score: Score, posteriors: efficiency.Posteriors) -> list | None:
    """The arguments of a score on the posteriors, or None if the score takes no weights and the
    posteriors carry them. Agreement's metrics per parameter score the first dataset alone.
    """
    match score:
        case 'bias' | 'rmse' | 'nrmse' | 'correlation' | 'z_score':
            return [posteriors.draws, posteriors.ground_truth, posteriors.weights]
        case 'contraction':
            prior_variances = np.full(posteriors.ground_truth.shape, PRIOR_VARIANCE)  # (b, p)
            return [posteriors.draws, posteriors.ground_truth, prior_variances, posteriors.weights]
        case 'mean_difference' | 'sigma_ratio':
            if posteriors.weights is not None:
                return None
            return [posteriors.draws[0], posteriors.reference[0]]
        case 'agreement_correlation':
            return [posteriors.draws, posteriors.reference, posteriors.weights]


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures both arms of every score on every cell of the grid of parameters."""
    for cell, posteriors in efficiency.iterate_posteriors():
        for score in OWN:
            arguments = arrange(score, posteriors)
            if arguments is None:
                continue
            efficiency.measure_arms(
                records,
                {**cell, 'score': score},
                arguments,
                wrapper=WRAPPERS[score],
                own=OWN[score],
                compare=efficiency.measure_gap,
            )


def measure_prediction(records: efficiency.Records) -> None:
    """Measures both arms of prediction's means, CRPS and PIT on every cell of its grid."""
    for cell, arguments in efficiency.iterate_cells(build=efficiency.build_replications):
        for score, (wrapper, own) in PREDICTION.items():
            efficiency.measure_arms(
                records,
                {**cell, 'part': 'prediction', 'score': score},
                arguments,
                wrapper=wrapper,
                own=own,
                compare=efficiency.measure_gap,
            )


def check_equality(records: efficiency.Records) -> None:
    """Compares both arms of every score on 10 seeds of each kind of data at 7 parameters and
    1,000 draws.
    """
    for kind in KINDS:
        for score in OWN:
            gaps = []
            all_within = True
            for seed in efficiency.SEEDS:
                rng = np.random.default_rng(seed)
                posteriors = efficiency.simulate_posteriors(7, 1_000, kind, rng)
                arguments = _arrange_for_equality(score, posteriors)
                if arguments is None:
                    break
                gap, within = efficiency.measure_gap(
                    WRAPPERS[score](*arguments), OWN[score](*arguments)
                )
                gaps += [gap]
                all_within &= within
            if not gaps:
                continue
            records.append(
                {
                    'part': 'equality',
                    'data': kind,
                    'score': score,
                    'difference': max(gaps),
                    'within_tolerance': all_within,
                }
            )


def _arrange_for_equality(score: Score, posteriors: efficiency.Posteriors) -> list | None:
    """The arguments of `arrange`, or None where agreement's metrics per parameter, which hold no
    absent parameter, meet the absent one.
    """
    absent = bool(np.isnan(posteriors.ground_truth).any())
    if absent and score in ('mean_difference', 'sigma_ratio'):
        return None
    return arrange(score, posteriors)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('moments', SETUP)
    measure_grid(records)
    measure_prediction(records)
    check_equality(records)
