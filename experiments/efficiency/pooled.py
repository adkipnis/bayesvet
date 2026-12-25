"""pooled.py measures W1, the Wasserstein-1 distance, as the area between the distribution
functions of both samples over their pooled sorted draws, against W1 through scipy's weighted
`wasserstein_distance`, and checks that both return the same numbers. Scipy sorts both samples
and their pool anew in one call per dataset and parameter. On the unweighted cells, it also
measures 0.4.0's W1 on the quantile functions, which takes no weights, looped over the datasets.
`bayesvet` keeps the quantile functions without weights and runs the pooled draws with weights.

    uv run python experiments/efficiency/pooled.py

pipeline:
---------
measure_grid     -> the time and peak memory of each arm in each cell   pooled.jsonl
check_equality   -> the largest difference on exact, weighted and tied draws, at equal and
                    unequal sizes
"""

from __future__ import annotations

from typing import Literal

import efficiency
import numpy as np
from scipy.stats import wasserstein_distance

from bayesvet.summaries import measure_mean, measure_moments
from bayesvet.utils import find_absent_in_draws, normalize_weights, split_chunks

KINDS = ['exact', 'weighted', 'tied']
# the candidate's 1,000 draws against the reference's 4,000 or its first 1,000
SIZES = ['unequal', 'equal']
SETUP = {**efficiency.SETUP, **efficiency.POSTERIOR_SETUP, 'kinds': KINDS, 'sizes': SIZES}

# =====================================================================================
# the pooled arm
# =====================================================================================
# copied from bayesvet at d937608, without its refusal of different shapes


def wasserstein_on_pooled_draws(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    absent = find_absent_in_draws(reference)  # (b, p)
    _, reference_sds = measure_moments(reference, absent=absent)  # (b, p)
    b, s_candidate, _ = candidate.shape
    s_reference = reference.shape[1]
    # each candidate draw steps F_c - F_r up by its weight, each reference draw down by 1/s'
    candidate_steps = normalize_weights(weights, (b, s_candidate))  # (b, s)
    distances = np.full(absent.shape, np.nan)  # (b, p)
    # an absent parameter's pair of a dataset and a parameter is never read
    datasets, parameters = np.nonzero(~absent)  # (pairs,), (pairs,)
    for chunk in split_chunks(len(datasets), s_candidate + s_reference):
        pair_datasets, pair_parameters = datasets[chunk], parameters[chunk]
        # advanced indices around a slice put the pairs first
        pooled = np.concatenate(
            [
                candidate[pair_datasets, :, pair_parameters],
                reference[pair_datasets, :, pair_parameters],
            ],
            axis=1,
        )  # (chunk, s + s')
        steps = np.concatenate(
            [
                candidate_steps[pair_datasets],
                np.full((len(pair_datasets), s_reference), -1 / s_reference),
            ],
            axis=1,
        )  # (chunk, s + s')
        # sort the pooled draws and carry their steps along
        order = np.argsort(pooled, axis=1)  # (chunk, s + s')
        sorted_draws = np.take_along_axis(pooled, order, axis=1)  # (chunk, s + s')
        # a NaN sorts last, so the ends hold any non-finite draw (the reference's raised above)
        if not np.all(np.isfinite(sorted_draws[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        sorted_steps = np.take_along_axis(steps, order, axis=1)  # (chunk, s + s')
        # F_c - F_r just after each pooled draw, constant up to the next one
        differences = np.cumsum(sorted_steps[:, :-1], axis=1)  # (chunk, s + s' - 1)
        # tied draws leave a gap of 0, so their order in the pool does not matter
        gaps = np.diff(sorted_draws, axis=1)  # (chunk, s + s' - 1)
        distances[pair_datasets, pair_parameters] = np.einsum('kn,kn->k', np.abs(differences), gaps)
    return distances / reference_sds  # (b, p)


# =====================================================================================
# the wrapper arm
# =====================================================================================
# the refusal and the SD of `bayesvet.utils`, as in the pooled arm, so that the arms differ only
# in how they compute W1


def wasserstein_with_scipy(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s)
) -> np.ndarray:
    # the mean refuses a non-finite draw of the candidate and invalid weights
    measure_mean(candidate, weights)
    _, reference_sds = measure_moments(reference)  # (b, p)
    b, _, p = candidate.shape
    distances = np.empty((b, p))
    for dataset in range(b):
        candidate_weights = None if weights is None else weights[dataset]
        for parameter in range(p):
            distances[dataset, parameter] = wasserstein_distance(
                candidate[dataset, :, parameter],
                reference[dataset, :, parameter],
                u_weights=candidate_weights,
            )
    return distances / reference_sds  # (b, p)


# =====================================================================================
# the quantile arm
# =====================================================================================
# copied from release 0.4.0 (d47ad94), with its refusal of different parameters left out, and
# looped over the datasets as a caller of 0.4.0 would


def wasserstein_with_quantiles(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
) -> np.ndarray:
    pairs = zip(candidate, reference, strict=True)
    return np.stack([_measure_quantile_w1(c, r) for c, r in pairs])  # (b, p)


def _measure_quantile_w1(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    _, reference_sds = measure_moments(reference)  # (p,)
    s_candidate, _ = candidate.shape
    s_reference, p = reference.shape
    distances = np.empty(p)
    # to get the area between both quantile functions, they must be on common intervals
    i_candidate, i_reference, widths = _align_quantile_functions(s_candidate, s_reference)
    for chunk in split_chunks(p, s_candidate + s_reference):
        # sort draws for the quantile functions and ensure they're finite
        candidate_ordered = _sort_columns(candidate[:, chunk])  # (chunk, s)
        reference_ordered = _sort_columns(reference[:, chunk])  # (chunk, s')
        if not np.all(np.isfinite(candidate_ordered[:, [0, -1]])):
            raise ValueError('a draw of the candidate is not finite')
        # gather the values for both quantile functions by indexing
        candidate_quantiles = candidate_ordered[:, i_candidate]  # (chunk, steps)
        reference_quantiles = reference_ordered[:, i_reference]  # (chunk, steps)
        # get Q_c - Q_r on each interval (row by row, so chunking doesn't change W1)
        differences = np.subtract(
            candidate_quantiles, reference_quantiles, order='C'
        )  # (chunk, steps)
        gaps = np.abs(differences, out=differences)  # (chunk, steps)
        # finally, get the area of rectangles between both quantile functions
        distances[chunk] = np.einsum('ku,u->k', gaps, widths)
    return distances / reference_sds  # (p,)


def _align_quantile_functions(
    s_candidate: int, s_reference: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # we first need to partition [0, 1] into s·s' equal units
    # a candidate bin of width 1/s then has to span s' units on [0, 1]
    candidate_levels = np.arange(1, s_candidate + 1) * s_reference  # (s,)
    reference_levels = np.arange(1, s_reference + 1) * s_candidate  # (s',)
    # the probability levels are thus whole units
    # now take the unique levels at which either of the quantile functions has a step
    common_levels = np.union1d(candidate_levels, reference_levels)  # (steps,)
    # from the common levels we can recover the corresponding indices exactly
    # - 1 makes a level that ends a bin stay in that bin
    i_candidate = (common_levels - 1) // s_reference  # (steps,)
    i_reference = (common_levels - 1) // s_candidate  # (steps,)
    # the interval widths are simply the normalized deltas between the levels
    widths = np.diff(common_levels, prepend=0) / (s_candidate * s_reference)  # (steps,)
    return i_candidate, i_reference, widths  # (steps,) each


def _sort_columns(
    draws: np.ndarray,  # (s, chunk)
) -> np.ndarray:
    # our copy in C order puts each column's draws side by side, which sorts them faster
    rows = draws.T.copy()  # (chunk, s)
    rows.sort()
    return rows  # (chunk, s)


# =====================================================================================
# the study
# =====================================================================================


def measure_grid(records: efficiency.Records) -> None:
    """Measures the scipy and the pooled arm on every cell of the grid of parameters, and the
    quantile arm on its unweighted cells.
    """
    for cell, posteriors in efficiency.iterate_posteriors():
        cell = {**cell, 'score': 'wasserstein'}
        arguments = [posteriors.draws, posteriors.reference, posteriors.weights]
        efficiency.measure_arms(
            records,
            cell,
            arguments,
            wrapper=wasserstein_with_scipy,
            own=wasserstein_on_pooled_draws,
            compare=efficiency.measure_gap,
        )
        if cell['weighted']:
            continue
        seconds, peak, _ = efficiency.measure_call(
            wasserstein_with_quantiles, posteriors.draws, posteriors.reference
        )
        records.append({**cell, 'arm': 'quantile', 'seconds': seconds, 'peak_gb': peak})


def check_equality(records: efficiency.Records) -> None:
    """Compares the scipy and the pooled arm on 10 seeds of each kind of data and each pair of
    sizes.
    """
    for kind in KINDS:
        for sizes in SIZES:
            gaps = []
            all_within = True
            for seed in efficiency.SEEDS:
                posteriors = efficiency.simulate_posterior_seed(kind, seed)
                arguments = _arrange_samples(posteriors, sizes)
                gap, within = efficiency.measure_gap(
                    wasserstein_with_scipy(*arguments), wasserstein_on_pooled_draws(*arguments)
                )
                gaps += [gap]
                all_within &= within
            records.append(
                {
                    'part': 'equality',
                    'data': kind,
                    'sizes': sizes,
                    'score': 'wasserstein',
                    'difference': max(gaps),
                    'within_tolerance': all_within,
                }
            )


def _arrange_samples(
    posteriors: efficiency.Posteriors, sizes: Literal['unequal', 'equal']
) -> list[np.ndarray | None]:
    """The candidate, its reference, cut to the candidate's size if `sizes` is equal, and the
    candidate's weights.
    """
    reference = posteriors.reference  # (b, s', p)
    if sizes == 'equal':
        reference = reference[:, : posteriors.draws.shape[1]]  # (b, s, p)
    return [posteriors.draws, reference, posteriors.weights]


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    records = efficiency.Records('pooled', SETUP)
    measure_grid(records)
    check_equality(records)
