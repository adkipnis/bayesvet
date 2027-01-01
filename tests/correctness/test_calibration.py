"""The calibration module's seams: the fractional ranks, the simultaneous bands, the
probabilistic calibration error, coverage and the coverage errors, each on the draws of b posteriors
against their ground truth.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from bayesvet import utils
from bayesvet.correctness import calibration

FIXTURES = Path(__file__).parent.parent / 'fixtures'


# =====================================================================================
# fractional ranks
# =====================================================================================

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
    ranks = calibration.fractional_ranks(DRAWS, GROUND_TRUTH, weights)
    assert ranks == pytest.approx(np.array([expected]))


def test_unweighted_ranks_equal_k_over_s_exactly() -> None:
    """Without weights a rank divides an exact count by s, where weights of 1/s would add their
    roundoff.
    """
    s = 1000
    draws = np.broadcast_to(np.arange(s, dtype=float)[:, None], (2 * s + 1, s, 1))  # (b, s, p)
    # ground truths -1/2, 0, 1/2, ..., s - 1/2 leave k = 0, 1/2, 1, ..., s draws below
    below = np.arange(2 * s + 1) / 2  # (b,)
    ranks = calibration.fractional_ranks(draws, (below - 1 / 2)[:, None])
    np.testing.assert_array_equal(ranks[:, 0], below / s)


def test_weights_scaled_per_dataset_give_the_same_ranks(
    posteriors: tuple[np.ndarray, np.ndarray],
) -> None:
    draws, ground_truth = posteriors
    weights = np.random.default_rng(0).random((5, 20))  # (b, s)
    scales = np.array([[1e-3], [0.5], [1.0], [2.0], [1e3]])  # (b, 1)
    ranks = calibration.fractional_ranks(draws, ground_truth, weights * scales)
    assert ranks == pytest.approx(calibration.fractional_ranks(draws, ground_truth, weights))


def test_equal_weights_give_the_unweighted_ranks(
    posteriors: tuple[np.ndarray, np.ndarray],
) -> None:
    draws, ground_truth = posteriors
    weights = np.full((5, 20), 7.3)  # (b, s)
    ranks = calibration.fractional_ranks(draws, ground_truth, weights)
    assert ranks == pytest.approx(calibration.fractional_ranks(draws, ground_truth))


@pytest.mark.parametrize(
    'weighted', [pytest.param(False, id='unweighted'), pytest.param(True, id='weighted')]
)
def test_chunks_of_datasets_give_the_ranks_of_one_chunk(
    monkeypatch, posteriors: tuple[np.ndarray, np.ndarray], weighted: bool
) -> None:
    """Chunks of 2 of the 5 datasets give each posterior the ranks it gets as one chunk."""
    draws, ground_truth = posteriors
    weights = np.random.default_rng(0).random((5, 20)) if weighted else None  # (b, s)
    whole = calibration.fractional_ranks(draws, ground_truth, weights)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    chunked = calibration.fractional_ranks(draws, ground_truth, weights)
    np.testing.assert_array_equal(chunked, whole)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_the_ranks_refuse_a_non_finite_draw_of_weight_0_in_a_later_chunk(
    monkeypatch, posteriors: tuple[np.ndarray, np.ndarray], value: float
) -> None:
    """Chunks of 2 of the 5 datasets put dataset 4 in the third chunk. A weight of 0 drops the
    draw from the rank, but its non-finite value still marks a failed sampler.
    """
    draws, ground_truth = posteriors
    draws = draws.copy()
    draws[4, 7, 1] = value
    weights = np.ones((5, 20))  # (b, s)
    weights[4, 7] = 0.0
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    with pytest.raises(ValueError, match='not finite'):
        calibration.fractional_ranks(draws, ground_truth, weights)


def test_an_absent_parameter_ranks_nan_and_the_other_datasets_rank_as_without_it(
    posteriors: tuple[np.ndarray, np.ndarray], absent: tuple[np.ndarray, np.ndarray]
) -> None:
    draws, ground_truth = posteriors
    ranks = calibration.fractional_ranks(*absent)
    held = [0, 2, 3, 4]
    assert np.isnan(ranks[1, 2])
    without = calibration.fractional_ranks(draws[held], ground_truth[held])
    whole = calibration.fractional_ranks(draws, ground_truth)
    np.testing.assert_allclose(ranks[held, 2], without[:, 2])
    np.testing.assert_allclose(ranks[:, :2], whole[:, :2])


def test_invalid_inputs_raise(
    spoiled: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str],
) -> None:
    inputs, message = spoiled
    with pytest.raises(ValueError, match=message):
        calibration.fractional_ranks(*inputs)


# =====================================================================================
# simultaneous bands
# =====================================================================================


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
    bands = calibration.simultaneous_bands(ranks, s, np.random.default_rng(0))
    np.testing.assert_allclose(bands.grid, expected)


def test_the_ecdf_is_the_share_of_ranks_at_or_below_each_point_of_the_grid() -> None:
    """Ranks from s = 3 draws, read at 1/4, 2/4 and 3/4."""
    ranks = np.array([[0.0, 2 / 3], [1 / 3, 2 / 3], [1 / 3, 1.0], [1.0, 1.0]])  # (b, p)
    bands = calibration.simultaneous_bands(ranks, 3, np.random.default_rng(0))
    np.testing.assert_allclose(bands.ecdf, [[0.25, 0.0], [0.75, 0.0], [0.75, 0.5]])


def test_one_seed_gives_one_bands() -> None:
    ranks = np.random.default_rng(6).random((40, 3))  # (b, p)
    first = calibration.simultaneous_bands(ranks, 99, np.random.default_rng(7))
    second = calibration.simultaneous_bands(ranks, 99, np.random.default_rng(7))
    for field in fields(calibration.Bands):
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
    bands = calibration.simultaneous_bands(ranks, s, np.random.default_rng(8), level)
    assert bands.gamma == pytest.approx([expected], rel=0.78)


def test_the_bands_count_only_the_datasets_that_hold_the_parameter() -> None:
    """The smaller count is simulated first, so it draws what a seed alone would draw."""
    ranks = np.random.default_rng(9).integers(0, 100, (30, 2)) / 99  # (b, p)
    ranks[:10, 1] = np.nan
    bands = calibration.simultaneous_bands(ranks, 99, np.random.default_rng(10))
    held = calibration.simultaneous_bands(ranks[10:, [1]], 99, np.random.default_rng(10))
    for field in ('ecdf', 'lower', 'upper', 'gamma'):
        np.testing.assert_array_equal(getattr(bands, field)[..., 1], getattr(held, field)[..., 0])
    whole = calibration.simultaneous_bands(ranks[:, [0]], 99, np.random.default_rng(10))
    np.testing.assert_array_equal(bands.ecdf[:, 0], whole.ecdf[:, 0])


@pytest.mark.filterwarnings('error')
def test_the_bands_of_a_parameter_absent_from_every_dataset_are_nan_without_a_warning() -> None:
    """A padded batch meets this case, and the other parameter keeps the bands of its own."""
    ranks = np.random.default_rng(12).integers(0, 100, (30, 2)) / 99  # (b, p)
    ranks[:, 1] = np.nan
    bands = calibration.simultaneous_bands(ranks, 99, np.random.default_rng(13))
    held = calibration.simultaneous_bands(ranks[:, [0]], 99, np.random.default_rng(13))
    for field in ('ecdf', 'lower', 'upper', 'gamma'):
        assert np.all(np.isnan(getattr(bands, field)[..., 1]))
        np.testing.assert_array_equal(getattr(bands, field)[..., 0], getattr(held, field)[..., 0])


def _leave_bands(b: int, s: int, rng: np.random.Generator) -> bool:
    """Whether the ECDF of b calibrated ranks from s draws leaves its bands anywhere."""
    ranks = rng.integers(0, s + 1, (b, 1)) / s  # (b, p)
    bands = calibration.simultaneous_bands(ranks, s, rng)
    return bool(np.any((bands.ecdf < bands.lower) | (bands.upper < bands.ecdf)))


@pytest.mark.slow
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


# =====================================================================================
# probabilistic calibration error
# =====================================================================================

# worked by hand: the area between the ranks' distribution function and the diagonal
WORKED_CALIBRATION_ERRORS = [
    pytest.param([0.5], 1 / 4, id='one rank of 1/2: area 1/8 + 1/8'),
    pytest.param([0.0, 0.0], 1 / 2, id='every ground truth below the draws: area 1/2'),
    pytest.param([0.0, 1.0], 1 / 4, id='one at each end: area 1/8 + 1/8'),
    pytest.param([1 / 8, 1 / 2, np.nan], 13 / 64, id='an absent parameter: area 5/64 + 1/8'),
    pytest.param([np.nan, np.nan], np.nan, id='absent from every dataset'),
]


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(('ranks', 'expected'), WORKED_CALIBRATION_ERRORS)
def test_the_probabilistic_calibration_error_is_the_area_between_the_ranks_ecdf_and_the_diagonal(
    ranks: list[float], expected: float
) -> None:
    """Scored beside a second parameter that is present in every dataset."""
    beside = np.zeros(len(ranks))  # (b,)
    both = np.column_stack([ranks, beside])  # (b, p)
    errors = calibration.probabilistic_calibration_error(both)  # (p,)
    assert errors == pytest.approx([expected, 1 / 2], nan_ok=True)


# =====================================================================================
# coverage
# =====================================================================================


def _measure_interval_coverage(
    draws: np.ndarray, ground_truth: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """The share of ground truths inside the draws' central intervals,
    whose ends are the draws' inverted-CDF quantiles.
    """
    shares = np.empty((len(levels), ground_truth.shape[1]))  # (levels, p)
    for index, level in enumerate(levels):
        lower = np.quantile(draws, (1 - level) / 2, axis=1, method='inverted_cdf')  # (b, p)
        upper = np.quantile(draws, (1 + level) / 2, axis=1, method='inverted_cdf')  # (b, p)
        inside = (lower <= ground_truth) & (ground_truth <= upper)  # (b, p)
        shares[index] = inside.mean(axis=0)
    return shares  # (levels, p)


def test_coverage_equals_the_share_of_ground_truths_inside_the_central_intervals() -> None:
    """Continuous draws hold no ties, and at s = 20 these levels put each end between draws,
    where reading the ranks and reading the quantiles agree.
    """
    rng = np.random.default_rng(4)
    draws = rng.standard_normal((200, 20, 2))  # (b, s, p)
    ground_truth = rng.standard_normal((200, 2)) * np.array([1.0, 2.0])  # (b, p)
    levels = np.array([0.55, 0.75, 0.95])  # (levels,)
    ranks = calibration.fractional_ranks(draws, ground_truth)
    shares = calibration.coverage(ranks, levels)
    np.testing.assert_allclose(shares, _measure_interval_coverage(draws, ground_truth, levels))


@pytest.mark.parametrize(
    'weights',
    [
        pytest.param(None, id='unweighted: the roundoff of k/s and of the level'),
        pytest.param(np.ones((2, 1000)), id="equal weights: a weighted sum's roundoff besides"),
    ],
)
def test_ranks_on_the_edges_of_the_levels_count_inside(weights: np.ndarray | None) -> None:
    """At s = 1,000 the ranks k/s land on both edges of every level 0.50, 0.51, ..., 0.99,
    where roundoff would put some of them outside.
    """
    s = 1000
    percents = np.arange(50, 100)  # (levels,)
    # the edge (1 ± level)/2 of level i/100 is the rank k/s for k = 5(100 ± i)
    edges = np.stack([5 * (100 - percents), 5 * (100 + percents)])  # (2, levels)
    indices = np.broadcast_to(np.arange(s)[:, None], (2, s, len(percents)))
    draws = indices.astype(float)  # (2, s, levels)
    # half a draw below draw k leaves exactly k draws below
    ranks = calibration.fractional_ranks(draws, edges - 0.5, weights)  # (2, levels)
    shares = calibration.coverage(ranks, percents / 100)  # (levels, levels)
    np.testing.assert_array_equal(np.diag(shares), 1.0)


def test_coverage_counts_only_the_datasets_that_hold_the_parameter(
    posteriors: tuple[np.ndarray, np.ndarray], absent: tuple[np.ndarray, np.ndarray]
) -> None:
    levels = np.array([0.5, 0.8])  # (levels,)
    shares = calibration.coverage(calibration.fractional_ranks(*absent), levels)
    ranks = calibration.fractional_ranks(*posteriors)
    held = calibration.coverage(ranks[[0, 2, 3, 4]], levels)
    np.testing.assert_array_equal(shares[:, 2], held[:, 2])
    np.testing.assert_array_equal(shares[:, :2], calibration.coverage(ranks, levels)[:, :2])


@pytest.mark.filterwarnings('error')
def test_coverage_of_a_parameter_absent_from_every_dataset_is_nan_without_a_warning() -> None:
    """Prediction meets this case as a dataset without a present outcome."""
    ranks = np.array([[0.5, np.nan], [0.2, np.nan]])  # (b, p)
    shares = calibration.coverage(ranks, np.array([0.5, 0.9]))  # (levels, p)
    assert np.all(np.isnan(shares[:, 1]))
    assert np.all(np.isfinite(shares[:, 0]))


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
    assert calibration.coverage_error(ranks) == pytest.approx([signed], abs=1e-12)
    assert calibration.absolute_coverage_error(ranks) == pytest.approx([absolute])


# =====================================================================================
# stored numbers
# =====================================================================================


@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
def test_the_calibration_returns_its_stored_numbers(suffix: str) -> None:
    """Release 0.2.0 scored the stored posteriors once (fixtures/stored.py), and release 0.8.2 the
    probabilistic calibration error's, so a change of their numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    draws = stored['draws']
    weights = stored['weights'] if suffix else None
    ranks = calibration.fractional_ranks(draws, stored['ground_truth'], weights)
    rng = np.random.default_rng(int(stored['seed']))
    bands = calibration.simultaneous_bands(ranks, draws.shape[1], rng)
    scores = {
        'fractional_ranks': ranks,
        'bands_gamma': bands.gamma,
        'bands_lower': bands.lower,
        'bands_upper': bands.upper,
        'probabilistic_calibration_error': calibration.probabilistic_calibration_error(ranks),
        'coverage': calibration.coverage(ranks, stored['levels']),
        'coverage_error': calibration.coverage_error(ranks),
        'absolute_coverage_error': calibration.absolute_coverage_error(ranks),
    }
    for name, score in scores.items():
        expected = stored[f'correctness_{name}{suffix}']
        np.testing.assert_allclose(score, expected, rtol=1e-12, err_msg=name)
