"""The nulls module's seams: the chain splits, the chain-split null, the random-split null,
the permutation null and its comparison.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from bayesvet import agreement, nulls

FIXTURES = Path(__file__).parent / 'fixtures'

# one dataset of four chains of two draws of one parameter (b, 4, s, p),
# chain c drawing 10c and then 10c + 1
INDEXED_CHAINS = np.array([[[[0.0], [1.0]], [[10.0], [11.0]], [[20.0], [21.0]], [[30.0], [31.0]]]])


def _record(
    candidate: np.ndarray, reference: np.ndarray, calls: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """A metric of zeros that records the halves it scores."""
    calls.append((candidate, reference))
    return np.zeros(len(candidate))  # (b,)


def _listed(calls: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[list, list]]:
    """Each recorded split's candidate and reference half as nested lists."""
    return [(candidate.tolist(), reference.tolist()) for candidate, reference in calls]


def test_four_chains_split_three_ways_with_chain_0_always_in_the_candidate_half() -> None:
    """Each half stacks its chains in index order and their draws in order,
    since C2ST's forest and folds read the rows by position.
    """
    calls = []
    nulls.chain_split_null(partial(_record, calls=calls), INDEXED_CHAINS)
    assert _listed(calls) == [
        ([[[0.0], [1.0], [10.0], [11.0]]], [[[20.0], [21.0], [30.0], [31.0]]]),
        ([[[0.0], [1.0], [20.0], [21.0]]], [[[10.0], [11.0], [30.0], [31.0]]]),
        ([[[0.0], [1.0], [30.0], [31.0]]], [[[10.0], [11.0], [20.0], [21.0]]]),
    ]


@pytest.mark.parametrize('count', [pytest.param(3, id='three'), pytest.param(5, id='five')])
def test_the_chain_split_null_refuses_another_count_of_chains_than_four(count: int) -> None:
    """Three chains cannot split two against two, and a fifth would be left out unnoticed."""
    chains = np.zeros((1, count, 2, 1))  # (b, c, s, p)
    with pytest.raises(ValueError, match='four chains'):
        nulls.chain_split_null(agreement.mean_difference, chains)


def _grand_mean_gap(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each dataset's candidate mean over all parameters minus the reference's,
    a metric BayesVet lacks.
    """
    return candidate.mean(axis=(1, 2)) - reference.mean(axis=(1, 2))  # (b,)


def _wrap_mean_difference(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The mean difference, wrapped so that the null cannot recognize it."""
    return agreement.mean_difference(candidate, reference)  # (b, p)


# one dataset of four chains of one draw at 0, 1, 2 and 4, split {0, 1} against {2, 4},
# {0, 2} against {1, 4} and {0, 4} against {1, 2}, worked by hand: mean differences -5/(2√2),
# -1/√2 and 1/√2, sigma ratios 1/2, 2/3 and 4, W1s 5/(2√2), 1/√2 and 3/√2, PIT distances 1, 1/2
# and 1/2, grand mean gaps -5/2, -3/2 and 1/2
HAND_CHAINS = np.array([[[[0.0]], [[1.0]], [[2.0]], [[4.0]]]])  # (b, 4, s, p)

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
    pytest.param(agreement.w1_distance, 13 / (6 * np.sqrt(2)), id='W1: as it is'),
    pytest.param(agreement.pit_distance, 2 / 3, id='PIT distance: as it is'),
    pytest.param(
        _wrap_mean_difference,
        -5 / (6 * np.sqrt(2)),
        id='a wrapped mean difference: as it is, since only identity is recognized',
    ),
    pytest.param(_grand_mean_gap, -7 / 6, id='a score per dataset BayesVet lacks: as it is'),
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


PER_PARAMETER = [
    pytest.param(agreement.mean_difference, id='mean difference'),
    pytest.param(agreement.sigma_ratio, id='sigma ratio'),
    pytest.param(agreement.w1_distance, id='W1'),
]


def test_the_chain_split_null_scores_each_dataset_of_a_batch_as_it_does_alone() -> None:
    """Each metric scores a dataset of a batch as it does alone (test_marginals),
    so W1 suffices to show that the splits keep each dataset's chains apart.
    """
    chains = np.random.default_rng(5).standard_normal((3, 4, 25, 2))  # (b, 4, s, p)
    null = nulls.chain_split_null(agreement.w1_distance, chains)
    for dataset in range(3):
        alone = nulls.chain_split_null(agreement.w1_distance, chains[dataset : dataset + 1])
        np.testing.assert_allclose(null[dataset], alone[0], rtol=1e-12)


def _record_random_splits(reference: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The halves the random-split null scores, its permutations from a generator of `seed`."""
    calls = []
    nulls.random_split_null(partial(_record, calls=calls), reference, np.random.default_rng(seed))
    return calls


# two datasets of seven draws of one parameter, dataset d drawing 10d + i at draw i
INDEXED_REFERENCE = (10.0 * np.arange(2)[:, None] + np.arange(7))[:, :, None]  # (b, s', p)


def test_the_random_split_null_splits_one_permutation_shared_by_every_dataset_three_times() -> None:
    """The candidate half takes the first ⌊7/2⌋ = 3 draws of a permutation, the reference half the
    other 4. Dataset 1's draws lie 10 above dataset 0's in every place of a shared permutation.
    """
    splits = _record_random_splits(INDEXED_REFERENCE, seed=6)
    sizes = [(candidate.shape[1], reference.shape[1]) for candidate, reference in splits]
    assert sizes == [(3, 4)] * 3
    candidate_draws = set()
    for candidate, reference in splits:
        permuted = np.concatenate([candidate, reference], axis=1)[:, :, 0]  # (b, s')
        assert sorted(permuted[0]) == list(range(7))
        assert (permuted[1] - permuted[0]).tolist() == [10.0] * 7
        candidate_draws.add(frozenset(candidate[0, :, 0]))
    assert len(candidate_draws) == 3


def _record_and_draw(
    candidate: np.ndarray,
    reference: np.ndarray,
    calls: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    """A metric of zeros that records the halves it scores and draws from the generator,
    as C2ST does.
    """
    rng.random()
    return _record(candidate, reference, calls)


def test_the_random_split_null_draws_its_splits_before_a_metric_that_shares_its_generator() -> None:
    """C2ST shares the null's generator through functools.partial,
    so the null draws its three permutations before the metric draws,
    and the splits stay those of the seed alone.
    """
    rng = np.random.default_rng(6)
    calls = []
    metric = partial(_record_and_draw, calls=calls, rng=rng)
    nulls.random_split_null(metric, INDEXED_REFERENCE, rng)
    alone = _record_random_splits(INDEXED_REFERENCE, seed=6)
    assert _listed(calls) == _listed(alone)


def test_the_random_split_null_averages_its_halves_as_the_chain_split_null_does() -> None:
    """Some of the recorded halves' mean differences lie below 0, so only the average of their
    absolute sizes, which the chain-split null's hand-worked table pins, gives the null.
    The metric draws nothing from the generator, so one seed gives the recorded halves.
    """
    reference = np.random.default_rng(7).standard_normal((2, 40, 3))  # (b, s', p)
    null = nulls.random_split_null(agreement.mean_difference, reference, np.random.default_rng(8))
    halves = _record_random_splits(reference, seed=8)
    scores = np.stack([agreement.mean_difference(*half) for half in halves])  # (3, b, p)
    np.testing.assert_allclose(null, np.abs(scores).mean(axis=0), rtol=1e-12)


def test_the_random_split_null_averages_the_pit_distance_of_its_halves() -> None:
    """The PIT distance is never negative, so its null is the plain mean of its halves' scores."""
    reference = np.random.default_rng(7).standard_normal((2, 40, 3))  # (b, s', p)
    null = nulls.random_split_null(agreement.pit_distance, reference, np.random.default_rng(8))
    halves = _record_random_splits(reference, seed=8)
    scores = np.stack([agreement.pit_distance(*half) for half in halves])  # (3, b, p)
    np.testing.assert_allclose(null, scores.mean(axis=0), rtol=1e-12)


def test_one_generator_seed_gives_one_random_split_null() -> None:
    reference = np.random.default_rng(9).standard_normal((2, 40, 3))  # (b, s', p)
    first = nulls.random_split_null(agreement.w1_distance, reference, np.random.default_rng(10))
    again = nulls.random_split_null(agreement.w1_distance, reference, np.random.default_rng(10))
    other = nulls.random_split_null(agreement.w1_distance, reference, np.random.default_rng(11))
    assert first.tolist() == again.tolist() != other.tolist()


# worked by hand: k of the N = 4 permuted statistics lie at or above the statistic
P_VALUES = [
    pytest.param(
        np.array([0.5]),
        np.array([[0.2], [0.5], [0.7], [0.1]]),
        np.array([3 / 5]),
        id='per dataset: 0.5 and 0.7, the tie counted',
    ),
    pytest.param(
        np.array([[0.5, 3.0]]),
        np.array([[[0.2, 1.0]], [[0.5, 2.0]], [[0.7, 2.5]], [[0.1, 2.9]]]),
        np.array([[3 / 5, 1 / 5]]),
        id='per parameter: none at or above 3, yet a p-value above 0',
    ),
    pytest.param(
        np.array([[0.5, np.nan]]),
        np.array([[[0.2, np.nan]], [[0.5, np.nan]], [[0.7, np.nan]], [[0.1, np.nan]]]),
        np.array([[3 / 5, np.nan]]),
        id='an absent parameter: NaN in the statistic and the whole null, so NaN',
    ),
]


@pytest.mark.parametrize(('statistic', 'null', 'expected'), P_VALUES)
def test_the_p_value_is_k_plus_1_over_n_plus_1(
    statistic: np.ndarray, null: np.ndarray, expected: np.ndarray
) -> None:
    """The observed labels count as one permutation, so a finite null never claims certainty."""
    comparison = nulls.Comparison(statistic=statistic, null=null)
    assert comparison.p_value == pytest.approx(expected, nan_ok=True)


NAN_COMPARISONS = [
    pytest.param(
        np.array([np.nan]),
        np.array([[0.2], [0.5]]),
        'statistic',
        id='a NaN statistic beside a finite null',
    ),
    pytest.param(
        np.array([[0.5, np.nan]]),
        np.array([[[0.2, 1.0]], [[0.5, 2.0]]]),
        'statistic',
        id="a NaN in one parameter's statistic beside its finite null",
    ),
    pytest.param(
        np.array([0.5]), np.array([[0.2], [np.nan]]), 'null', id='a NaN in part of the null'
    ),
    pytest.param(
        np.array([0.5]),
        np.array([[np.nan], [np.nan]]),
        'null',
        id='a NaN null beside a finite statistic',
    ),
]


@pytest.mark.parametrize(('statistic', 'null', 'name'), NAN_COMPARISONS)
def test_a_comparison_refuses_a_nan_that_marks_no_absent_parameter(
    statistic: np.ndarray, null: np.ndarray, name: str
) -> None:
    """Every comparison with NaN is false, so a NaN statistic would get the smallest p-value
    1/(N + 1), and a NaN in the null would drop out of the count.
    Only a NaN in the statistic and in the whole null together marks an absent parameter.
    """
    with pytest.raises(ValueError, match=f'the {name} holds a NaN'):
        nulls.Comparison(statistic=statistic, null=null)


def _size_gap(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each dataset's candidate size minus its reference's, blind to the draws."""
    return np.full(len(candidate), candidate.shape[1] - reference.shape[1])  # (b,)


def test_the_permutation_null_keeps_the_sample_sizes() -> None:
    """A statistic of the sizes alone takes one value on every permutation,
    which a shuffle split back anywhere but at the candidate's size would move.
    """
    rng = np.random.default_rng(0)
    candidate, reference = rng.standard_normal((2, 6, 2)), rng.standard_normal((2, 4, 2))
    comparison = nulls.permutation_null(_size_gap, candidate, reference, rng, permutations=9)
    assert comparison.null.tolist() == [[2, 2]] * 9


# the candidate's deviation at one parameter of one dataset, as its shift and its scale
DEVIATIONS = [
    pytest.param(agreement.w1_distance, 1.0, 1.0, id='W1: shifted up'),
    pytest.param(agreement.pit_distance, 1.0, 1.0, id='PIT distance: shifted up'),
    pytest.param(agreement.mean_difference, 1.0, 1.0, id='mean difference: shifted up'),
    pytest.param(agreement.mean_difference, -1.0, 1.0, id='mean difference: shifted down'),
    pytest.param(agreement.sigma_ratio, 0.0, 3.0, id='sigma ratio: three times as wide'),
    pytest.param(agreement.sigma_ratio, 0.0, 1 / 3, id='sigma ratio: a third as wide'),
]


@pytest.mark.parametrize(('metric', 'shift', 'scale'), DEVIATIONS)
def test_only_the_deviating_parameter_of_the_deviating_dataset_gets_the_smallest_p_value(
    metric: nulls.Metric, shift: float, scale: float
) -> None:
    """Each metric per parameter gets a null and a p-value per dataset and parameter, the smallest
    1/(N + 1), and a signed metric gets it for a deviation in either direction.
    A shuffle that stayed inside each sample would leave the score unmoved, at a p-value of 1.
    """
    rng = np.random.default_rng(1)
    deviating = np.zeros((2, 3), dtype=bool)  # (b, p)
    deviating[1, 1] = True
    shifts = np.where(deviating, shift, 0.0)[:, None, :]  # (b, 1, p)
    scales = np.where(deviating, scale, 1.0)[:, None, :]  # (b, 1, p)
    candidate = rng.standard_normal((2, 60, 3)) * scales + shifts  # (b, s, p)
    reference = rng.standard_normal((2, 40, 3))  # (b, s', p)
    comparison = nulls.permutation_null(metric, candidate, reference, rng, permutations=99)
    p_values = comparison.p_value  # (b, p)
    assert p_values[deviating].tolist() == [1 / 100]
    assert p_values[~deviating].min() > 0.01


# one dataset of a candidate at 0 and 1 against a reference at 2 and 4, worked by hand:
# mean difference -5/(2√2), sigma ratio 1/2
FOLDED_STATISTICS = [
    pytest.param(
        agreement.mean_difference, 5 / (2 * np.sqrt(2)), id='mean difference: by its absolute size'
    ),
    pytest.param(
        agreement.sigma_ratio, 2.0, id='sigma ratio: by its absolute logarithm, as a ratio'
    ),
]


@pytest.mark.parametrize(('metric', 'expected'), FOLDED_STATISTICS)
def test_the_permutation_null_folds_a_signed_statistic_as_the_split_nulls_do(
    metric: nulls.Metric, expected: float
) -> None:
    """A signed metric's comparison holds the folded score, so that it reads on the scale of the
    split nulls, which fold it alike.
    """
    candidate = np.array([[[0.0], [1.0]]])  # (b, s, p)
    reference = np.array([[[2.0], [4.0]]])  # (b, s', p)
    rng = np.random.default_rng(0)
    comparison = nulls.permutation_null(metric, candidate, reference, rng, permutations=1)
    assert comparison.statistic == pytest.approx(expected)


def _pad(value: float) -> tuple[np.ndarray, np.ndarray]:
    """Two datasets' samples, parameter 0 absent from dataset 1, where the candidate holds
    `value` in every draw.
    """
    rng = np.random.default_rng(12)
    candidate = rng.standard_normal((2, 30, 2))  # (b, s, p)
    reference = rng.standard_normal((2, 20, 2))  # (b, s', p)
    candidate[1, :, 0] = value
    reference[1, :, 0] = np.nan
    return candidate, reference


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('value', [0.0, np.inf])
def test_an_absent_parameter_gets_a_nan_comparison_whatever_the_candidate_holds_there(
    value: float,
) -> None:
    """A method's padded output may hold anything at an absent parameter, which a shuffle would
    otherwise carry into the reference half. A p-value is NaN only where the statistic and
    the whole null are NaN together, and the comparison matches that of a candidate padded
    with NaN.
    """
    padded = nulls.permutation_null(
        agreement.w1_distance, *_pad(value), np.random.default_rng(13), permutations=9
    )
    blank = nulls.permutation_null(
        agreement.w1_distance, *_pad(np.nan), np.random.default_rng(13), permutations=9
    )
    assert np.isnan(padded.p_value).tolist() == [[False, False], [True, False]]
    np.testing.assert_array_equal(padded.statistic, blank.statistic)
    np.testing.assert_array_equal(padded.null, blank.null)


def _compared_at(
    candidate: np.ndarray, reference: np.ndarray, seed: int
) -> tuple[list[float], list[list[float]]]:
    """C2ST and its permutation null, every draw from a generator of `seed`."""
    rng = np.random.default_rng(seed)
    c2st = partial(agreement.c2st, rng=rng)
    comparison = nulls.permutation_null(c2st, candidate, reference, rng, permutations=2)
    return comparison.statistic.tolist(), comparison.null.tolist()


@pytest.mark.slow
def test_c2st_s_null_stays_finite_at_an_absent_parameter() -> None:
    """C2ST leaves an absent parameter's column out of each classifier, so it scores every
    dataset, and the candidate's padding reaches no shuffled half, whatever it holds.
    """
    padded = _compared_at(*_pad(np.inf), seed=14)
    blank = _compared_at(*_pad(np.nan), seed=14)
    assert np.isfinite(padded[1]).all()
    assert padded == blank


@pytest.mark.slow
def test_one_generator_seed_gives_one_comparison() -> None:
    """The generator drives the shuffles and, through functools.partial, C2ST's forest and folds.
    Each C2ST fits five forests, so two permutations suffice.
    """
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((1, 60, 3)), rng.standard_normal((1, 40, 3))
    first = _compared_at(candidate, reference, seed=3)
    again = _compared_at(candidate, reference, seed=3)
    other = _compared_at(candidate, reference, seed=4)
    assert first == again != other


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_chain_split_null_returns_its_stored_numbers(metric: nulls.Metric) -> None:
    """Release 0.1.0 scored the reference of C2ST's stored samples, cut into four chains,
    once (fixtures/stored.py), so a change of its numbers fails before a minor release.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    chains = samples['reference'].reshape(1, 4, 125, 3)  # (b, 4, s'/4, p)
    null = nulls.chain_split_null(metric, chains)
    assert null[0] == pytest.approx(stored[f'{metric.__name__}_chain_split_null'], rel=1e-12)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_permutation_null_returns_its_stored_numbers(metric: nulls.Metric) -> None:
    """Release 0.1.0 scored C2ST's stored samples once (fixtures/stored.py), and release 0.5.0
    folded the signed metrics' nulls and p-values,
    so a change of its shuffles or its p-values fails before a minor release.
    NumPy's generator shuffles alike on every CPU, so the p-values match exactly.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    rng = np.random.default_rng(int(stored['seed']))
    candidate, reference = samples['candidate'][None], samples['reference'][None]
    comparison = nulls.permutation_null(metric, candidate, reference, rng)
    name = metric.__name__
    assert comparison.null[:, 0] == pytest.approx(stored[f'{name}_permutation_null'], rel=1e-12)
    assert comparison.p_value[0].tolist() == stored[f'{name}_p_value'].tolist()


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_random_split_null_returns_its_stored_numbers(metric: nulls.Metric) -> None:
    """Release 0.5.0 split the reference of the stored posteriors, one with an absent parameter,
    once (fixtures/stored.py), so a change of its splits or its numbers fails before a minor
    release.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    rng = np.random.default_rng(int(stored['seed']))
    null = nulls.random_split_null(metric, stored['reference'], rng)
    expected = stored[f'agreement_{metric.__name__}_random_split_null']
    np.testing.assert_allclose(null, expected, rtol=1e-12)
