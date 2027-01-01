"""stored.py stores the numbers that each release returns on fixed draws.
Release 0.1.0 scored the samples of c2st.npz: each metric per parameter, its chain-split null
on the reference cut into four chains, and its permutation null.
Release 0.2.0 scored posteriors drawn here and stored beside the numbers: correctness, whose
keys start with `correctness_`, and agreement's correlation against a reference,
each with and without weights, whose keys end in `_weighted`.
Release 0.3.0 scored predictives drawn here and stored beside the numbers: prediction, whose keys
start with `prediction_`, each with and without weights.
Release 0.5.0 scored agreement's metrics per parameter on the posteriors against the reference,
with and without weights, and their random-split nulls, whose keys start with `agreement_`,
and C2ST with each classifier on the first datasets.
Release 0.6.0 scored the PIT distance as releases 0.1.0 and 0.5.0 scored the other metrics per
parameter.
Release 0.7.0 halved the PIT distance's numbers, since it no longer doubles the area, and kept
its p-values.
Release 0.8.0 moved the contraction from correctness to summaries, which keeps its key and numbers.
Release 0.8.2 scored the probabilistic calibration error as release 0.2.0 scored the rest of
correctness.

It runs once, from the repository root at the latest release commit:
    uv run python tests/fixtures/stored.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import norm

from bayesvet import agreement, correctness, nulls, prediction, summaries

# the generator of the nulls, of the bands and of C2ST
SEED = 1

# the metrics of agreement per parameter
PER_PARAMETER = (
    agreement.bias,
    agreement.sigma_ratio,
    agreement.w1_distance,
    agreement.pit_distance,
)

# the posteriors' generator, sizes and the levels at which their coverage is read
POSTERIOR_SEED = 2
DATASETS, DRAWS, REFERENCE_DRAWS, PARAMETERS = 50, 99, 100, 3
LEVELS = [0.5, 0.8, 0.95]

# C2ST fits five classifiers per dataset, so it scores only the first datasets,
# dataset 1 with its absent parameter among them
C2ST_DATASETS = 5

# the predictives' generator and sizes
PREDICTIVE_SEED = 3
PREDICTIVE_DATASETS, PREDICTIVE_DRAWS, OUTCOMES = 20, 50, 20


def draw_posteriors(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Exact posteriors of normal means, each seen once with noise of SD 1 under a normal prior
    of its own SD. The values are rounded to two decimals, so ties occur,
    and parameter 2 is absent from dataset 1, its values NaN as a padded array holds them.
    """
    shape = (DATASETS, PARAMETERS)
    prior_sds = rng.uniform(0.5, 2.0, shape)  # (b, p)
    ground_truth = rng.normal(0.0, prior_sds)  # (b, p)
    observations = rng.normal(ground_truth, 1.0)  # (b, p)
    # the conjugate posterior's variance, prior_sds² / (prior_sds² + 1),
    # is also the observation's share in the posterior mean
    shrinkages = prior_sds**2 / (prior_sds**2 + 1)  # (b, p)
    means = (shrinkages * observations)[:, None, :]  # (b, 1, p)
    sds = np.sqrt(shrinkages)[:, None, :]  # (b, 1, p)
    posteriors = {
        'draws': rng.normal(means, sds, (DATASETS, DRAWS, PARAMETERS)).round(2),
        'ground_truth': ground_truth.round(2),
        'weights': rng.exponential(1.0, (DATASETS, DRAWS)),  # (b, s)
        'prior_variances': prior_sds**2,
        'reference': rng.normal(means, sds, (DATASETS, REFERENCE_DRAWS, PARAMETERS)).round(2),
    }
    posteriors['draws'][1, :, 2] = np.nan
    posteriors['ground_truth'][1, 2] = np.nan
    posteriors['prior_variances'][1, 2] = np.nan
    posteriors['reference'][1, :, 2] = np.nan
    return posteriors


def score_posteriors(
    posteriors: dict[str, np.ndarray], weights: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Correctness' numbers on the posteriors and agreement's against the reference."""
    draws, ground_truth = posteriors['draws'], posteriors['ground_truth']
    reference = posteriors['reference']
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)
    bands = correctness.simultaneous_bands(ranks, DRAWS, np.random.default_rng(SEED))
    contraction = summaries.measure_contraction(
        draws, posteriors['prior_variances'], weights, np.isnan(ground_truth)
    )
    numbers = {
        'correctness_fractional_ranks': ranks,
        'correctness_bands_gamma': bands.gamma,
        'correctness_bands_lower': bands.lower,
        'correctness_bands_upper': bands.upper,
        'correctness_probabilistic_calibration_error': (
            correctness.probabilistic_calibration_error(ranks)
        ),
        'correctness_coverage': correctness.coverage(ranks, np.array(LEVELS)),
        'correctness_coverage_error': correctness.coverage_error(ranks),
        'correctness_absolute_coverage_error': correctness.absolute_coverage_error(ranks),
        'correctness_contraction': contraction,
        'correlation': agreement.correlation(draws, reference, weights),
    }
    recoveries = (
        correctness.bias,
        correctness.rmse,
        correctness.nrmse,
        correctness.correlation,
        correctness.z_score,
    )
    for metric in recoveries:
        numbers[f'correctness_{metric.__name__}'] = metric(draws, ground_truth, weights)
    for metric in PER_PARAMETER:
        numbers[f'agreement_{metric.__name__}'] = metric(draws, reference, weights)
    c2st_weights = None if weights is None else weights[:C2ST_DATASETS]
    for classifier in ('forest', 'mlp'):
        numbers[f'agreement_c2st_{classifier}'] = agreement.c2st(
            draws[:C2ST_DATASETS],
            reference[:C2ST_DATASETS],
            np.random.default_rng(SEED),
            c2st_weights,
            classifier,
        )
    return numbers


def score_random_splits(reference: np.ndarray) -> dict[str, np.ndarray]:
    """The random-split null of each metric per parameter on the posteriors' reference."""
    numbers = {}
    for metric in PER_PARAMETER:
        null = nulls.random_split_null(metric, reference, np.random.default_rng(SEED))
        numbers[f'agreement_{metric.__name__}_random_split_null'] = null
    return numbers


def draw_predictives(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The predictives of exact posteriors of a regression slope β, each from 20 outcomes
    y_i = β x_i + ε_i with ε_i ~ N(0, 1) under the prior β ~ N(0, 1).
    The outcomes and replications are rounded to one decimal, so ties occur. The binary outcomes
    are [y_i > 0], whose probability under a draw of β is Φ(β x_i).
    Outcome 3 is absent from dataset 1, its values NaN as a padded array holds them.
    """
    b, s, n = PREDICTIVE_DATASETS, PREDICTIVE_DRAWS, OUTCOMES
    covariates = rng.normal(0.0, 1.0, (b, n))
    slopes = rng.normal(0.0, 1.0, (b, 1))
    outcomes = (slopes * covariates + rng.normal(0.0, 1.0, (b, n))).round(1)  # (b, n)
    covariates[1, 3] = np.nan
    outcomes[1, 3] = np.nan
    # the conjugate posterior of β from the present outcomes
    precisions = 1 + np.nansum(covariates**2, axis=1)  # (b,)
    means = np.nansum(covariates * outcomes, axis=1) / precisions  # (b,)
    draws = rng.normal(means[:, None], 1 / np.sqrt(precisions)[:, None], (b, s))
    predicted = draws[:, :, None] * covariates[:, None, :]  # (b, s, n)
    replications = (predicted + rng.normal(0.0, 1.0, (b, s, n))).round(1)  # (b, s, n)
    # the maximum and the mean of each replicated and observed dataset
    statistics = np.stack(
        [np.nanmax(replications, axis=2), np.nanmean(replications, axis=2)], axis=-1
    )  # (b, s, 2)
    observed = np.stack([np.nanmax(outcomes, axis=1), np.nanmean(outcomes, axis=1)], axis=-1)
    return {
        'log_likelihood': norm.logpdf(outcomes[:, None, :], predicted, 1.0),  # (b, s, n)
        'replications': replications,
        'outcomes': outcomes,
        'statistics': statistics,
        'observed_statistics': observed,  # (b, 2)
        'probabilities': norm.cdf(predicted),  # (b, s, n)
        'binary_outcomes': np.where(np.isnan(outcomes), np.nan, outcomes > 0),  # (b, n)
        'predictive_weights': rng.exponential(1.0, (b, s)),
    }


def score_predictives(
    predictives: dict[str, np.ndarray], weights: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Prediction's numbers on the predictives."""
    log_likelihood = predictives['log_likelihood']
    replications, outcomes = predictives['replications'], predictives['outcomes']
    binary = predictives['probabilities'], predictives['binary_outcomes']
    statistics = predictives['statistics'], predictives['observed_statistics']
    left_out = prediction.loo(log_likelihood, weights)
    pits = prediction.pit(replications, outcomes, np.random.default_rng(SEED), weights)
    return {
        'prediction_nll': prediction.nll(log_likelihood, weights),
        'prediction_lpd': prediction.lpd(log_likelihood, weights),
        'prediction_loo_nll': left_out.nll,
        'prediction_loo_elpd': left_out.elpd,
        'prediction_loo_khat': left_out.khat,
        'prediction_crps': prediction.crps(replications, outcomes, weights),
        'prediction_pit': pits,
        'prediction_coverage': prediction.coverage(pits, np.array(LEVELS)),
        'prediction_coverage_error': prediction.coverage_error(pits),
        'prediction_absolute_coverage_error': prediction.absolute_coverage_error(pits),
        'prediction_predictive_p_value': prediction.predictive_p_value(*statistics, weights),
        'prediction_rmse': prediction.rmse(replications, outcomes, weights),
        'prediction_r2': prediction.r2(replications, outcomes, weights),
        'prediction_brier': prediction.brier(*binary, weights),
        'prediction_auc': prediction.auc(*binary, weights),
    }


if __name__ == '__main__':
    samples = np.load(Path(__file__).with_name('c2st.npz'))
    # one dataset, whose numbers are stored without the batch axis
    candidate, reference = samples['candidate'][None], samples['reference'][None]
    chains = reference.reshape(1, 4, 125, 3)  # (b, 4, s'/4, p)
    numbers = {}
    for metric in PER_PARAMETER:
        name = metric.__name__
        comparison = nulls.permutation_null(
            metric, candidate, reference, np.random.default_rng(SEED)
        )
        numbers |= {
            name: metric(candidate, reference)[0],
            f'{name}_chain_split_null': nulls.chain_split_null(metric, chains)[0],
            f'{name}_permutation_null': comparison.null[:, 0],
            f'{name}_p_value': comparison.p_value[0],
        }
    posteriors = draw_posteriors(np.random.default_rng(POSTERIOR_SEED))
    predictives = draw_predictives(np.random.default_rng(PREDICTIVE_SEED))
    numbers |= score_posteriors(posteriors, None) | score_predictives(predictives, None)
    numbers |= score_random_splits(posteriors['reference'])
    weighted = score_posteriors(posteriors, posteriors['weights']) | score_predictives(
        predictives, predictives['predictive_weights']
    )
    numbers |= {f'{name}_weighted': value for name, value in weighted.items()}
    np.savez(
        Path(__file__).with_suffix('.npz'),
        seed=SEED,
        levels=np.array(LEVELS),
        **posteriors,
        **predictives,
        **numbers,
    )
