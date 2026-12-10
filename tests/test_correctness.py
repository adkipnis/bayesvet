"""The correctness module's seams: the fractional ranks, the simultaneous bands, the coverage
and the coverage errors, each on the draws of b posteriors against their ground truth.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from bayesvet import correctness

FIXTURES = Path(__file__).parent / 'fixtures'

# four draws of two parameters in one dataset, each ground truth tied with one draw
DRAWS = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])  # (b, s, p)
GROUND_TRUTH = np.array([[2.0, 3.0]])  # (b, p)

HAND_RANKS = [
    pytest.param(
        None, [0.625, 0.875], id='unweighted: 2 below and 1 tied of 4, 3 below and 1 tied'
    ),
    pytest.param(
        np.array([[0.1, 0.2, 0.3, 0.4]]),
        [0.45, 0.8],
        id='weighted: 0.1 + 0.2 + 0.3/2, 0.1 + 0.2 + 0.3 + 0.4/2',
    ),
    pytest.param(
        np.array([[0.0, 0.2, 0.3, 0.5]]),
        [0.35, 0.75],
        id='a weight of 0 drops its draw: 0.2 + 0.3/2, 0.2 + 0.3 + 0.5/2',
    ),
]


@pytest.mark.parametrize(('weights', 'expected'), HAND_RANKS)
def test_the_ranks_of_four_draws_with_a_tie_match_their_values_worked_by_hand(
    weights: np.ndarray | None, expected: list[float]
) -> None:
    ranks = correctness.fractional_ranks(DRAWS, GROUND_TRUTH, weights)
    assert ranks == pytest.approx(np.array([expected]))


def _draw_posteriors(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draws of 5 posteriors of 3 parameters and their ground truth,
    rounded to one decimal so ties are common.
    """
    draws = rng.standard_normal((5, 20, 3)).round(1)  # (b, s, p)
    ground_truth = rng.standard_normal((5, 3)).round(1)  # (b, p)
    return draws, ground_truth


def test_weights_scaled_per_dataset_give_the_same_ranks() -> None:
    rng = np.random.default_rng(0)
    draws, ground_truth = _draw_posteriors(rng)
    weights = rng.random((5, 20))  # (b, s)
    scales = np.array([[1e-3], [0.5], [1.0], [2.0], [1e3]])  # (b, 1)
    ranks = correctness.fractional_ranks(draws, ground_truth, weights * scales)
    assert ranks == pytest.approx(correctness.fractional_ranks(draws, ground_truth, weights))


def test_equal_weights_give_the_unweighted_ranks() -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(1))
    weights = np.full((5, 20), 7.3)  # (b, s)
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)
    assert ranks == pytest.approx(correctness.fractional_ranks(draws, ground_truth))


def _remove_parameter(
    draws: np.ndarray, ground_truth: np.ndarray, dataset: int, parameter: int, pad: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the draws and the ground truth with one parameter absent from one dataset,
    its draws NaN as a padded array would hold them, or else left as a network's output.
    """
    draws = draws.copy()
    ground_truth = ground_truth.copy()
    if pad:
        draws[dataset, :, parameter] = np.nan
    ground_truth[dataset, parameter] = np.nan
    return draws, ground_truth


def test_an_absent_parameter_gets_a_nan_rank_and_leaves_the_others_unchanged() -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(2))
    ranks = correctness.fractional_ranks(*_remove_parameter(draws, ground_truth, 1, 2))
    expected = correctness.fractional_ranks(draws, ground_truth)
    expected[1, 2] = np.nan
    np.testing.assert_array_equal(ranks, expected)


def _measure_interval_coverage(
    draws: np.ndarray, ground_truth: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """The share of ground truths inside the draws' central intervals,
    whose ends are the draws' inverted-CDF quantiles.
    """
    shares = np.empty((len(levels), ground_truth.shape[1]))  # (l, p)
    for index, level in enumerate(levels):
        lower = np.quantile(draws, (1 - level) / 2, axis=1, method='inverted_cdf')  # (b, p)
        upper = np.quantile(draws, (1 + level) / 2, axis=1, method='inverted_cdf')  # (b, p)
        inside = (lower <= ground_truth) & (ground_truth <= upper)  # (b, p)
        shares[index] = inside.mean(axis=0)
    return shares  # (l, p)


def test_coverage_equals_the_share_of_ground_truths_inside_the_central_intervals() -> None:
    """Continuous draws hold no ties, and at s = 20 these levels put each end between draws,
    where reading the ranks and reading the quantiles agree.
    """
    rng = np.random.default_rng(4)
    draws = rng.standard_normal((200, 20, 2))  # (b, s, p)
    ground_truth = rng.standard_normal((200, 2)) * np.array([1.0, 2.0])  # (b, p)
    levels = np.array([0.55, 0.75, 0.95])  # (l,)
    ranks = correctness.fractional_ranks(draws, ground_truth)
    shares = correctness.coverage(ranks, levels)
    np.testing.assert_allclose(shares, _measure_interval_coverage(draws, ground_truth, levels))


def test_ranks_on_the_edges_of_the_levels_count_inside() -> None:
    """At s = 1,000 the ranks k/s land on both edges of every level 0.50, 0.51, ..., 0.99,
    and the roundoff of a weighted sum would put some of them outside.
    """
    s = 1000
    percents = np.arange(50, 100)  # (l,)
    # the edge (1 ± level)/2 of level i/100 is the rank k/s for k = 5(100 ± i)
    edges = np.stack([5 * (100 - percents), 5 * (100 + percents)])  # (2, l)
    draws = np.broadcast_to(np.arange(s)[:, None], (2, s, len(percents))).astype(float)  # (2, s, l)
    # half a draw below draw k leaves exactly k draws below
    ranks = correctness.fractional_ranks(draws, edges - 0.5)  # (2, l)
    shares = correctness.coverage(ranks, percents / 100)  # (l, l)
    np.testing.assert_array_equal(np.diag(shares), 1.0)


def test_coverage_counts_only_the_datasets_that_hold_the_parameter() -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(5))
    levels = np.array([0.5, 0.8])  # (l,)
    absent = _remove_parameter(*_remove_parameter(draws, ground_truth, 0, 1), 3, 1)
    shares = correctness.coverage(correctness.fractional_ranks(*absent), levels)
    ranks = correctness.fractional_ranks(draws, ground_truth)
    held = correctness.coverage(ranks[[1, 2, 4]], levels)
    np.testing.assert_array_equal(shares[:, 1], held[:, 1])
    np.testing.assert_array_equal(shares[:, [0, 2]], correctness.coverage(ranks, levels)[:, [0, 2]])


def _place_ranks(centered: int, outside: int) -> np.ndarray:
    """Ranks of one parameter: `centered` at 1/2, inside every interval,
    and `outside` at 0, outside every interval below level 1.
    """
    return np.repeat([0.5, 0.0], [centered, outside])[:, None]  # (b, 1)


@pytest.mark.parametrize(
    ('ranks', 'signed', 'absolute'),
    [
        pytest.param(
            _place_ranks(1, 0), 0.255, 0.255, id='coverage 1: 1 minus the mean level 0.745'
        ),
        pytest.param(
            _place_ranks(1, 1), -0.245, 0.245, id='coverage 0.5: below every level by 0 to 0.49'
        ),
        pytest.param(
            _place_ranks(149, 51),
            0.0,
            0.125,
            id='coverage 0.745 crosses the diagonal: off by 0.005 to 0.245 twice over',
        ),
    ],
)
def test_the_coverage_errors_match_their_values_worked_by_hand(
    ranks: np.ndarray, signed: float, absolute: float
) -> None:
    """The errors average over the levels 0.50, 0.51, ..., 0.99, whose mean is 0.745."""
    assert correctness.coverage_error(ranks) == pytest.approx([signed], abs=1e-12)
    assert correctness.absolute_coverage_error(ranks) == pytest.approx([absolute])


@pytest.mark.parametrize(
    ('s', 'expected'),
    [
        pytest.param(3, np.array([1, 2, 3]) / 4, id='every inner point of the lattice j/4'),
        pytest.param(999, np.arange(1, 1000) / 1000, id='999 inner points, all kept'),
        pytest.param(1000, np.arange(2, 1001, 2) / 1001, id='1,000 inner points, every 2nd kept'),
        pytest.param(1999, np.arange(1, 1000) / 1000, id='1,999 inner points, every 2nd kept'),
    ],
)
def test_the_grid_is_the_lattice_of_the_ranks_thinned_to_at_most_999_points(
    s: int, expected: np.ndarray
) -> None:
    ranks = np.array([[0.0], [1.0]])  # (b, p)
    bands = correctness.simultaneous_bands(ranks, s, np.random.default_rng(0))
    np.testing.assert_allclose(bands.grid, expected)


def test_the_ecdf_is_the_share_of_ranks_at_or_below_each_point_of_the_grid() -> None:
    """Ranks from s = 3 draws, read at 1/4, 2/4 and 3/4."""
    ranks = np.array([[0.0, 2 / 3], [1 / 3, 2 / 3], [1 / 3, 1.0], [1.0, 1.0]])  # (b, p)
    bands = correctness.simultaneous_bands(ranks, 3, np.random.default_rng(0))
    np.testing.assert_allclose(bands.ecdf, [[0.25, 0.0], [0.75, 0.0], [0.75, 0.5]])


def test_one_seed_gives_one_bands() -> None:
    ranks = np.random.default_rng(6).random((40, 3))  # (b, p)
    first = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(7))
    second = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(7))
    for field in fields(correctness.Bands):
        np.testing.assert_array_equal(getattr(first, field.name), getattr(second, field.name))


def _read_bayesplot_gammas() -> list:
    """bayesplot's exact γ per count of ranks, draws behind each rank and level."""
    stored = np.load(FIXTURES / 'gamma.npz')
    cases = zip(stored['count'], stored['s'], stored['level'], stored['gamma'])
    return [
        pytest.param(int(count), int(s), float(level), float(gamma), id=f'b={count} s={s} {level}')
        for count, s, level, gamma in cases
    ]


@pytest.mark.parametrize(('count', 's', 'level', 'expected'), _read_bayesplot_gammas())
def test_gamma_lies_near_bayesplots(count: int, s: int, level: float, expected: float) -> None:
    """A coarse check that the simulation computes bayesplot's γ, since γ spreads over seeds:
    at b = 1,000, s = 999 and level 0.99 its SD over 50 seeds is 0.26 of its mean,
    and the test allows 3 of those.
    The bands' level test below checks what the spread does to the bands.
    """
    ranks = np.full((count, 1), 0.5)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, s, np.random.default_rng(8), level)
    assert bands.gamma == pytest.approx([expected], rel=0.78)


def test_the_bands_count_only_the_datasets_that_hold_the_parameter() -> None:
    """The smaller count is simulated first, so it draws what a seed alone would draw."""
    ranks = np.random.default_rng(9).integers(0, 100, (30, 2)) / 99  # (b, p)
    ranks[:10, 1] = np.nan
    bands = correctness.simultaneous_bands(ranks, 99, np.random.default_rng(10))
    held = correctness.simultaneous_bands(ranks[10:, [1]], 99, np.random.default_rng(10))
    for field in ('ecdf', 'lower', 'upper', 'gamma'):
        np.testing.assert_array_equal(getattr(bands, field)[..., 1], getattr(held, field)[..., 0])
    whole = correctness.simultaneous_bands(ranks[:, [0]], 99, np.random.default_rng(10))
    np.testing.assert_array_equal(bands.ecdf[:, 0], whole.ecdf[:, 0])


def _leave_bands(b: int, s: int, rng: np.random.Generator) -> bool:
    """Whether the ECDF of b calibrated ranks from s draws leaves its bands anywhere."""
    ranks = rng.integers(0, s + 1, (b, 1)) / s  # (b, p)
    bands = correctness.simultaneous_bands(ranks, s, rng)
    return bool(np.any((bands.ecdf < bands.lower) | (bands.upper < bands.ecdf)))


@pytest.mark.parametrize(
    ('b', 's'),
    [
        pytest.param(50, 99, id='b below s'),
        pytest.param(1000, 19, id='b far above s, where bands for continuous values fail'),
    ],
)
def test_calibrated_ranks_leave_the_bands_in_about_1_minus_level_of_seeds(b: int, s: int) -> None:
    """Over 400 seeds the share has a binomial SD of 0.011 around 0.05,
    and the test allows 3 of those.
    """
    generators = np.random.default_rng(11).spawn(400)
    share = np.mean([_leave_bands(b, s, rng) for rng in generators])
    assert share == pytest.approx(0.05, abs=0.0327)


def _center_draws(ground_truth: np.ndarray, delta: float) -> np.ndarray:
    """Three draws per posterior, 1 apart around the ground truth plus `delta`,
    so each posterior mean lies `delta` from its ground truth.
    """
    spacing = np.array([-1.0, 0.0, 1.0])[None, :, None]  # (1, s, 1)
    return ground_truth[:, None, :] + delta + spacing  # (b, s, p)


@pytest.mark.parametrize(
    'delta',
    [
        pytest.param(0.0, id='posterior means equal to the ground truth'),
        pytest.param(0.7, id='a shift up'),
        pytest.param(-0.7, id='a shift down'),
    ],
)
def test_a_shift_by_delta_gives_bias_delta_rmse_its_size_and_correlation_1(delta: float) -> None:
    ground_truth = np.random.default_rng(12).standard_normal((6, 2))  # (b, p)
    draws = _center_draws(ground_truth, delta)
    assert correctness.bias(draws, ground_truth) == pytest.approx([delta, delta], abs=1e-12)
    assert correctness.rmse(draws, ground_truth) == pytest.approx([abs(delta)] * 2, abs=1e-12)
    assert correctness.correlation(draws, ground_truth) == pytest.approx([1.0, 1.0])


def test_the_nrmse_is_the_rmse_over_the_ground_truths_sd_with_ddof_1() -> None:
    """Ground truths 0 and 2 have the SD √2 with ddof=1 and 1 with ddof=0,
    and a shift by 1 gives the RMSE 1.
    """
    ground_truth = np.array([[0.0], [2.0]])  # (b, p)
    draws = _center_draws(ground_truth, 1.0)
    assert correctness.nrmse(draws, ground_truth) == pytest.approx([1 / np.sqrt(2)])


@pytest.mark.parametrize(
    ('draws', 'ground_truth', 'z_scores', 'contractions'),
    [
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[3.0], [5.0], [7.0]]]),
            np.array([[1.0], [7.0]]),
            [[0.5], [-1.0]],
            [[7 / 9], [7 / 9]],
            id='means 2 and 5 with SD 2 against 1 and 7: (2 - 1)/2, (5 - 7)/2, 1 - 4/18',
        ),
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[1.0], [3.0], [5.0]]]),
            np.array([[2.0], [3.0]]),
            [[0.0], [0.0]],
            [[-7.0], [-7.0]],
            id='SD 2 wider than the ground truths 2 and 3: 1 - 4/0.5 is negative',
        ),
    ],
)
def test_the_z_score_and_contraction_of_two_datasets_match_their_values_worked_by_hand(
    draws: np.ndarray, ground_truth: np.ndarray, z_scores: list, contractions: list
) -> None:
    """The ground truths' variance across the datasets has ddof=1."""
    assert correctness.z_score(draws, ground_truth) == pytest.approx(np.array(z_scores))
    assert correctness.contraction(draws, ground_truth) == pytest.approx(np.array(contractions))


PER_DATASET = [
    pytest.param(correctness.z_score, id='z-score'),
    pytest.param(correctness.contraction, id='contraction'),
]

PADS = [
    pytest.param(True, id='draws padded with NaN'),
    pytest.param(False, id="draws left as a network's output"),
]


@pytest.mark.parametrize('metric', PER_DATASET)
@pytest.mark.parametrize('pad', PADS)
def test_an_absent_parameter_scores_nan_and_the_other_datasets_score_as_without_it(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray], pad: bool
) -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(13))
    scores = metric(*_remove_parameter(draws, ground_truth, 1, 2, pad))
    held = [0, 2, 3, 4]
    assert np.isnan(scores[1, 2])
    np.testing.assert_allclose(scores[held, 2], metric(draws[held], ground_truth[held])[:, 2])
    np.testing.assert_allclose(scores[:, :2], metric(draws, ground_truth)[:, :2])


ACROSS_DATASETS = [
    pytest.param(correctness.rmse, id='RMSE'),
    pytest.param(correctness.nrmse, id='NRMSE'),
    pytest.param(correctness.bias, id='bias'),
    pytest.param(correctness.correlation, id='correlation'),
]


@pytest.mark.parametrize('metric', ACROSS_DATASETS)
@pytest.mark.parametrize('pad', PADS)
def test_the_statistics_across_datasets_count_only_the_datasets_that_hold_the_parameter(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray], pad: bool
) -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(14))
    statistics = metric(*_remove_parameter(draws, ground_truth, 1, 2, pad))
    held = [0, 2, 3, 4]
    np.testing.assert_allclose(statistics[2], metric(draws[held], ground_truth[held])[2])
    np.testing.assert_allclose(statistics[:2], metric(draws, ground_truth)[:2])


def _spoil(where: str, value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draws, ground truth and weights with one entry of `where` set to `value`."""
    draws, ground_truth = _draw_posteriors(np.random.default_rng(3))
    weights = np.ones((5, 20))  # (b, s)
    spoiled = {'draws': draws, 'ground_truth': ground_truth, 'weights': weights}
    spoiled[where][(0,) * spoiled[where].ndim] = value
    return draws, ground_truth, weights


@pytest.mark.parametrize(
    ('where', 'value'),
    [
        pytest.param('draws', np.nan, id='a NaN draw of a present parameter: a failed sampler'),
        pytest.param('draws', np.inf, id='an infinite draw'),
        pytest.param('ground_truth', -np.inf, id='an infinite ground truth'),
        pytest.param('weights', np.nan, id='a NaN weight'),
        pytest.param('weights', np.inf, id='an infinite weight'),
        pytest.param('weights', -0.1, id='a negative weight'),
    ],
)
@pytest.mark.parametrize(
    'metric',
    [pytest.param(correctness.fractional_ranks, id='ranks'), *ACROSS_DATASETS, *PER_DATASET],
)
def test_invalid_inputs_raise(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], where: str, value: float
) -> None:
    with pytest.raises(ValueError):
        metric(*_spoil(where, value))
