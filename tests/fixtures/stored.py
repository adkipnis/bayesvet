"""stored.py stores the numbers that each release returns on fixed draws.
Release 0.1.0 scored the samples of c2st.npz: each metric per parameter, its chain-split null
on the reference cut into four chains, and its permutation null.
Release 0.2.0 scored posteriors drawn here and stored beside the numbers: correctness, whose
keys start with `correctness_`, and agreement's correlation against a reference,
each with and without weights, whose keys end in `_weighted`.

It runs once, from the repository root at the latest release commit:
    uv run python tests/fixtures/stored.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bayesvet import agreement, correctness, nulls

# the generator of the permutation null and of the bands
SEED = 1

# the posteriors' generator, sizes and the levels at which their coverage is read
POSTERIOR_SEED = 2
DATASETS, DRAWS, REFERENCE_DRAWS, PARAMETERS = 50, 99, 100, 3
LEVELS = [0.5, 0.8, 0.95]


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
    """Correctness' numbers on the posteriors and agreement's correlation against the reference."""
    draws, ground_truth = posteriors['draws'], posteriors['ground_truth']
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)
    bands = correctness.simultaneous_bands(ranks, DRAWS, np.random.default_rng(SEED))
    contraction = correctness.contraction(
        draws, ground_truth, posteriors['prior_variances'], weights
    )
    numbers = {
        'correctness_fractional_ranks': ranks,
        'correctness_bands_gamma': bands.gamma,
        'correctness_bands_lower': bands.lower,
        'correctness_bands_upper': bands.upper,
        'correctness_coverage': correctness.coverage(ranks, np.array(LEVELS)),
        'correctness_coverage_error': correctness.coverage_error(ranks),
        'correctness_absolute_coverage_error': correctness.absolute_coverage_error(ranks),
        'correctness_contraction': contraction,
        'correlation': agreement.correlation(draws, posteriors['reference'], weights),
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
    return numbers


if __name__ == '__main__':
    samples = np.load(Path(__file__).with_name('c2st.npz'))
    candidate, reference = samples['candidate'], samples['reference']
    chains = reference.reshape(4, 125, 3)  # (4, s'/4, p)
    numbers = {}
    for metric in (agreement.mean_difference, agreement.sigma_ratio, agreement.wasserstein):
        name = metric.__name__
        comparison = nulls.permutation_null(
            metric, candidate, reference, np.random.default_rng(SEED)
        )
        numbers |= {
            name: metric(candidate, reference),
            f'{name}_chain_split_null': nulls.chain_split_null(metric, chains),
            f'{name}_permutation_null': comparison.null,
            f'{name}_p_value': comparison.p_value,
        }
    posteriors = draw_posteriors(np.random.default_rng(POSTERIOR_SEED))
    numbers |= score_posteriors(posteriors, None)
    weighted = score_posteriors(posteriors, posteriors['weights'])
    numbers |= {f'{name}_weighted': value for name, value in weighted.items()}
    np.savez(
        Path(__file__).with_suffix('.npz'),
        seed=SEED,
        levels=np.array(LEVELS),
        **posteriors,
        **numbers,
    )
