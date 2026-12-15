"""The nulls module's seams: the chain splits, the chain-split null,
the permutation null and its comparison.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from bayesvet import agreement, nulls

FIXTURES = Path(__file__).parent / 'fixtures'

# four chains of two draws of one parameter, chain c drawing 10c and then 10c + 1
INDEXED_CHAINS = np.array([[[0.0], [1.0]], [[10.0], [11.0]], [[20.0], [21.0]], [[30.0], [31.0]]])


def _listed(splits: tuple[tuple[np.ndarray, np.ndarray], ...]) -> list[tuple[list, list]]:
    """Each split's candidate and reference half as nested lists."""
    return [(candidate.tolist(), reference.tolist()) for candidate, reference in splits]


def test_four_chains_split_three_ways_with_chain_0_always_in_the_candidate_half() -> None:
    """Each half stacks its chains in index order and their draws in order,
    since C2ST's forest and folds read the rows by position.
    """
    splits = nulls.split_chains(INDEXED_CHAINS)
    assert _listed(splits) == [
        ([[0.0], [1.0], [10.0], [11.0]], [[20.0], [21.0], [30.0], [31.0]]),
        ([[0.0], [1.0], [20.0], [21.0]], [[10.0], [11.0], [30.0], [31.0]]),
        ([[0.0], [1.0], [30.0], [31.0]], [[10.0], [11.0], [20.0], [21.0]]),
    ]


@pytest.mark.parametrize('count', [pytest.param(3, id='three'), pytest.param(5, id='five')])
def test_the_splits_refuse_another_count_of_chains_than_four(count: int) -> None:
    """Three chains cannot split two against two, and a fifth would be left out unnoticed."""
    chains = np.zeros((count, 2, 1))  # (c, s, p)
    with pytest.raises(ValueError, match='four chains'):
        nulls.split_chains(chains)


def _grand_mean_gap(candidate: np.ndarray, reference: np.ndarray) -> float:
    """The candidate's mean over all parameters minus the reference's, a metric BayesVet lacks."""
    return float(candidate.mean() - reference.mean())


def _measure_mean_difference_alone(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The mean difference of one dataset, wrapped so that the null cannot recognize it."""
    return agreement.mean_difference(candidate[None], reference[None])[0]  # (p,)


# four chains of one draw at 0, 1, 2 and 4, split {0, 1} against {2, 4}, {0, 2} against {1, 4}
# and {0, 4} against {1, 2}, worked by hand: mean differences -5/(2√2), -1/√2 and 1/√2,
# sigma ratios 1/2, 2/3 and 4, W1s 5/(2√2), 1/√2 and 3/√2, grand mean gaps -5/2, -3/2 and 1/2
HAND_CHAINS = np.array([[[0.0]], [[1.0]], [[2.0]], [[4.0]]])  # (4, s, p)

CHAIN_SPLIT_NULLS = [
    pytest.param(
        agreement.mean_difference,
        3 / (2 * np.sqrt(2)),
        id='mean difference: by its absolute size, though the splits differ in sign',
    ),
    pytest.param(
        agreement.sigma_ratio,
        12 ** (1 / 3),
        id='sigma ratio: by its absolute logarithm, though two ratios lie below 1',
    ),
    pytest.param(agreement.wasserstein, 13 / (6 * np.sqrt(2)), id='W1: as it is'),
    pytest.param(
        _measure_mean_difference_alone,
        -5 / (6 * np.sqrt(2)),
        id='a wrapped mean difference: as it is, since only identity is recognized',
    ),
    pytest.param(_grand_mean_gap, -7 / 6, id='a float BayesVet lacks: as it is'),
]


@pytest.mark.parametrize(('metric', 'expected'), CHAIN_SPLIT_NULLS)
def test_the_chain_split_null_averages_the_three_splits_scored_by_hand(
    metric: nulls.Metric, expected: float
) -> None:
    """W1's row also catches swapped halves,
    which the absolute size and the absolute logarithm cannot see.
    """
    null = nulls.chain_split_null(metric, HAND_CHAINS)
    assert null == pytest.approx(expected)


# worked by hand: k of the B = 4 permuted statistics lie at or above the statistic
P_VALUES = [
    pytest.param(
        0.5, np.array([0.2, 0.5, 0.7, 0.1]), 3 / 5, id='a float: 0.5 and 0.7, the tie counted'
    ),
    pytest.param(
        np.array([0.5, 3.0]),
        np.array([[0.2, 1.0], [0.5, 2.0], [0.7, 2.5], [0.1, 2.9]]),
        [3 / 5, 1 / 5],
        id='per parameter: none at or above 3, yet a p-value above 0',
    ),
]


@pytest.mark.parametrize(('statistic', 'null', 'expected'), P_VALUES)
def test_the_p_value_is_k_plus_1_over_n_plus_1(
    statistic: float | np.ndarray, null: np.ndarray, expected: float | list[float]
) -> None:
    """The observed labels count as one permutation, so a finite null never claims certainty."""
    comparison = nulls.Comparison(statistic=statistic, null=null)
    assert comparison.p_value == pytest.approx(expected)


NAN_COMPARISONS = [
    pytest.param(np.nan, np.array([0.2, 0.5]), 'statistic', id='a NaN statistic'),
    pytest.param(
        np.array([0.5, np.nan]),
        np.array([[0.2, 1.0], [0.5, 2.0]]),
        'statistic',
        id="a NaN in one parameter's statistic",
    ),
    pytest.param(0.5, np.array([0.2, np.nan]), 'null', id='a NaN in the null'),
]


@pytest.mark.parametrize(('statistic', 'null', 'name'), NAN_COMPARISONS)
def test_a_comparison_refuses_a_nan_in_its_statistic_or_null(
    statistic: float | np.ndarray, null: np.ndarray, name: str
) -> None:
    """Every comparison with NaN is false, so a NaN statistic would get the smallest p-value
    1/(N + 1), and a NaN in the null would drop out of the count.
    """
    with pytest.raises(ValueError, match=f'the {name} holds a NaN'):
        nulls.Comparison(statistic=statistic, null=null)


def _size_gap(candidate: np.ndarray, reference: np.ndarray) -> int:
    """The candidate's size minus the reference's, blind to the draws."""
    return len(candidate) - len(reference)


def test_the_permutation_null_keeps_the_sample_sizes() -> None:
    """A statistic of the sizes alone takes one value on every permutation,
    which a shuffle split back anywhere but at the candidate's size would move.
    """
    rng = np.random.default_rng(0)
    candidate, reference = rng.standard_normal((6, 2)), rng.standard_normal((4, 2))
    comparison = nulls.permutation_null(_size_gap, candidate, reference, rng, permutations=9)
    assert comparison.null.tolist() == [2] * 9


def test_only_the_shifted_parameter_gets_the_smallest_p_value_1_over_n_plus_1() -> None:
    """W1 per parameter gets a null and a p-value per parameter.
    A shuffle that stayed inside each sample would leave W1 unmoved, at a p-value of 1.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((60, 3))  # (s, p)
    reference = rng.standard_normal((40, 3)) + np.array([0.0, 1.0, 0.0])  # (s', p)
    comparison = nulls.permutation_null(
        agreement.wasserstein, candidate, reference, rng, permutations=99
    )
    p_values = comparison.p_value
    assert p_values[1] == 1 / 100
    assert min(p_values[0], p_values[2]) > 0.01


def _measure_c2st_alone(
    candidate: np.ndarray, reference: np.ndarray, rng: np.random.Generator
) -> float:
    """C2ST of one dataset, since the permutation null passes one dataset's draws."""
    return float(agreement.c2st(candidate[None], reference[None], rng)[0])


def _compared_at(
    candidate: np.ndarray, reference: np.ndarray, seed: int
) -> tuple[float, list[float]]:
    """C2ST and its permutation null, every draw from a generator of `seed`."""
    rng = np.random.default_rng(seed)
    c2st = partial(_measure_c2st_alone, rng=rng)
    comparison = nulls.permutation_null(c2st, candidate, reference, rng, permutations=2)
    return comparison.statistic, comparison.null.tolist()


@pytest.mark.slow
def test_one_generator_seed_gives_one_comparison() -> None:
    """The generator drives the shuffles and, through functools.partial, C2ST's forest and folds.
    Each C2ST fits five forests, so two permutations suffice.
    """
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((60, 3)), rng.standard_normal((40, 3))
    first = _compared_at(candidate, reference, seed=3)
    again = _compared_at(candidate, reference, seed=3)
    other = _compared_at(candidate, reference, seed=4)
    assert first == again != other


PER_PARAMETER = [
    pytest.param(agreement.mean_difference, id='mean difference'),
    pytest.param(agreement.sigma_ratio, id='sigma ratio'),
    pytest.param(agreement.wasserstein, id='W1'),
]


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_chain_split_null_returns_its_stored_numbers(metric: nulls.Metric) -> None:
    """Release 0.1.0 scored the reference of C2ST's stored samples, cut into four chains,
    once (fixtures/stored.py), so a change of its numbers fails before a minor release.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    chains = samples['reference'].reshape(4, 125, 3)  # (4, s'/4, p)
    null = nulls.chain_split_null(metric, chains)
    assert null == pytest.approx(stored[f'{metric.__name__}_chain_split_null'], rel=1e-12)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_permutation_null_returns_its_stored_numbers(metric: nulls.Metric) -> None:
    """Release 0.1.0 scored C2ST's stored samples once (fixtures/stored.py),
    so a change of its shuffles or its p-values fails before a minor release.
    NumPy's generator shuffles alike on every CPU, so the p-values match exactly.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    rng = np.random.default_rng(int(stored['seed']))
    comparison = nulls.permutation_null(metric, samples['candidate'], samples['reference'], rng)
    name = metric.__name__
    assert comparison.null == pytest.approx(stored[f'{name}_permutation_null'], rel=1e-12)
    assert comparison.p_value.tolist() == stored[f'{name}_p_value'].tolist()
