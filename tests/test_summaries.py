"""The summaries module's seams: each posterior's weighted mean, SD and central credible interval,
and the weights and draws they refuse.
"""

from __future__ import annotations

import numpy as np
import pytest

from bayesvet import summaries, utils


@pytest.mark.parametrize(
    'weights',
    [pytest.param(None, id='unweighted'), pytest.param(np.full((4, 20), 0.3), id='equal weights')],
)
def test_the_moments_match_numpys_mean_and_sd_with_ddof_1(weights) -> None:
    draws = np.random.default_rng(0).standard_normal((4, 20, 3))  # (b, s, p)
    means, sds = summaries.measure_moments(draws, weights)
    np.testing.assert_allclose(means, draws.mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(sds, draws.std(axis=1, ddof=1), rtol=1e-12)


def test_the_unweighted_mean_of_a_count_is_an_exact_share() -> None:
    """Three 1s among ten draws average to 0.3, as numpy's mean gives it,
    where ten weights of 0.1 would sum them to 0.30000000000000004.
    """
    draws = np.array([[[1.0]] * 3 + [[0.0]] * 7])  # (b, s, p)
    assert summaries.measure_mean(draws)[0, 0] == 0.3


def test_the_weighted_mean_and_sd_of_four_draws_match_their_values_worked_by_hand() -> None:
    """Draws 0, 1, 2, 3 weighted 0.1 to 0.4 have the mean 0.2 + 0.6 + 1.2 = 2 and the weighted sum
    of squares 0.4 + 0.2 + 0 + 0.4 = 1, which over 1 - Σw² = 0.7 gives the variance 1/0.7.
    The denominator 1 - 1/s of ddof=1 would give 1/0.75.
    """
    draws = np.array([[[0.0], [1.0], [2.0], [3.0]]])  # (b, s, p)
    weights = np.array([[0.1, 0.2, 0.3, 0.4]])  # (b, s)
    assert summaries.measure_mean(draws, weights) == pytest.approx(np.array([[2.0]]))
    _, sds = summaries.measure_moments(draws, weights)
    assert sds == pytest.approx(np.sqrt([[1 / 0.7]]))


@pytest.mark.parametrize(
    'weights',
    [
        pytest.param(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), id='all 0'),
        pytest.param(np.array([[1.0, 2.0, 3.0], [0.0, 5.0, 0.0]]), id='on one draw'),
    ],
)
def test_weights_resting_on_fewer_than_2_draws_raise(weights: np.ndarray) -> None:
    """They mark a failed importance sampler, whose summaries would be NaN, read as an absent
    parameter, or rest on one draw.
    """
    draws = np.zeros((2, 3, 1))  # (b, s, p)
    with pytest.raises(ValueError, match='fewer than 2 draws'):
        summaries.measure_mean(draws, weights)


def test_a_posterior_of_one_draw_has_no_sd_and_raises() -> None:
    """Its SD with ddof=1 is NaN, which would read as an absent parameter."""
    draws = np.zeros((1, 1, 1))  # (b, s, p)
    with pytest.raises(ValueError, match='one draw'):
        summaries.measure_moments(draws)


def test_weights_that_lack_a_leading_axis_of_the_draws_raise() -> None:
    """Weights per dataset beside draws per group would broadcast against the groups,
    and with as many groups as datasets they would give a wrong mean without an error.
    """
    draws = np.zeros((3, 3, 4, 1))  # (b, m, s, p)
    weights = np.ones((3, 4))  # (b, s)
    with pytest.raises(ValueError, match='shape'):
        summaries.measure_mean(draws, weights)


def test_draws_of_groups_give_the_sds_of_their_reshape_to_one_posterior_per_group() -> None:
    """The mean and SD read the draws on axis -2, so (b, m, s, p) draws of m groups per dataset
    need no reshape to (b × m, s, p).
    """
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((2, 3, 20, 2))  # (b, m, s, p)
    weights = rng.random((2, 3, 20))  # (b, m, s)
    _, sds = summaries.measure_moments(draws, weights)  # (b, m, p)
    _, flat = summaries.measure_moments(
        draws.reshape(6, 20, 2), weights.reshape(6, 20)
    )  # (b × m, p)
    np.testing.assert_array_equal(sds, flat.reshape(2, 3, 2))


# =====================================================================================
# chunks
# =====================================================================================

DRAWS = np.random.default_rng(1).standard_normal((5, 20, 3))  # (b, s, p)
WEIGHTS = np.random.default_rng(2).uniform(0.5, 1.5, size=(5, 20))  # (b, s)


def _measure_interval_90(
    draws: np.ndarray, weights: np.ndarray | None = None, absent: np.ndarray | bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The 90% interval, called as the moments are."""
    return summaries.measure_intervals(draws, 0.9, weights, absent)


MOMENTS = [
    pytest.param(summaries.measure_mean, id='the mean'),
    pytest.param(summaries.measure_moments, id='the mean and SD'),
]

SUMMARIES = MOMENTS + [pytest.param(_measure_interval_90, id='the interval')]


@pytest.mark.parametrize('measure', SUMMARIES)
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_a_non_finite_draw_in_a_later_chunk_raises(monkeypatch, measure, value: float) -> None:
    """Chunks of 2 of the 5 datasets put dataset 4 in the third chunk."""
    draws = DRAWS.copy()
    draws[4, 7, 1] = value
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    with pytest.raises(ValueError, match='not finite'):
        measure(draws, WEIGHTS)


@pytest.mark.parametrize(
    'measure',
    [
        pytest.param(summaries.measure_moments, id='the mean and SD'),
        pytest.param(_measure_interval_90, id='the interval'),
    ],
)
@pytest.mark.parametrize(
    'weights', [pytest.param(None, id='unweighted'), pytest.param(WEIGHTS, id='weighted')]
)
def test_chunks_of_datasets_give_the_summaries_of_one_chunk(monkeypatch, measure, weights) -> None:
    """Chunks of 2 of the 5 datasets give each posterior the summaries it gets as one chunk."""
    whole = measure(DRAWS, weights)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    chunked = measure(DRAWS, weights)
    np.testing.assert_array_equal(chunked[0], whole[0])
    np.testing.assert_array_equal(chunked[1], whole[1])


@pytest.mark.parametrize(
    'shape',
    [
        pytest.param((0, 20, 3), id='no datasets split into no chunk'),
        pytest.param((5, 20, 0), id='datasets of no values split into chunks'),
    ],
)
def test_an_empty_batch_gives_empty_moments(shape) -> None:
    """A batch of no datasets or no parameters gives empty moments, as in 0.3.0, not an error."""
    means, sds = summaries.measure_moments(np.zeros(shape))
    assert means.shape == sds.shape == shape[:1] + shape[2:]


@pytest.mark.parametrize('measure', SUMMARIES)
def test_a_nan_draw_of_weight_0_raises(measure) -> None:
    """A weight of 0 drops its draw from the moments, but its NaN still marks a failed sampler."""
    draws = DRAWS.copy()
    draws[2, 7, 1] = np.nan
    weights = WEIGHTS.copy()
    weights[2, 7] = 0.0
    with pytest.raises(ValueError, match='not finite'):
        measure(draws, weights)


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('measure', MOMENTS)
@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_the_draws_of_an_absent_parameter_are_not_refused(measure, value: float) -> None:
    """They may be a network's output for a parameter the dataset lacks, here with one NaN or
    infinite draw, and pass without a warning.
    """
    draws = DRAWS.copy()
    draws[2, 7, 1] = value
    absent = np.zeros((5, 3), dtype=bool)  # (b, p)
    absent[2, 1] = True
    measure(draws, WEIGHTS, absent)


# =====================================================================================
# credible intervals
# =====================================================================================


def test_the_interval_of_draws_1_to_100_at_level_90_spans_draws_5_to_95() -> None:
    """Each edge is the smallest draw whose share of the draws reaches 5% or 95%."""
    draws = np.arange(1.0, 101.0)[None, :, None]  # (b, s, p)
    lower, upper = summaries.measure_intervals(draws, 0.9)
    assert lower.tolist() == [[5.0]]
    assert upper.tolist() == [[95.0]]


def test_the_weighted_interval_of_four_draws_matches_its_edges_worked_by_hand() -> None:
    """Draws 0, 1, 2, 3 weighted 0.1 to 0.4 reach the cumulative weights 0.1, 0.3, 0.6 and 1,
    so at level 0.5 the edge 0.25 falls on draw 1 and the edge 0.75 on draw 3.
    """
    draws = np.array([[[0.0], [1.0], [2.0], [3.0]]])  # (b, s, p)
    weights = np.array([[0.1, 0.2, 0.3, 0.4]])  # (b, s)
    lower, upper = summaries.measure_intervals(draws, 0.5, weights)
    assert lower.tolist() == [[1.0]]
    assert upper.tolist() == [[3.0]]


@pytest.mark.parametrize('level', [0.5, 0.8, 0.9, 0.95])
def test_equal_weights_give_the_unweighted_interval(level: float) -> None:
    """99 draws put no edge exactly on a step of the cumulative weights, where their rounding
    may pick the next draw.
    """
    draws = np.random.default_rng(3).standard_normal((4, 99, 3))  # (b, s, p)
    weights = np.full((4, 99), 0.3)  # (b, s)
    unweighted = summaries.measure_intervals(draws, level)
    weighted = summaries.measure_intervals(draws, level, weights)
    np.testing.assert_array_equal(weighted[0], unweighted[0])
    np.testing.assert_array_equal(weighted[1], unweighted[1])


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_an_absent_parameter_gets_a_nan_interval(value: float) -> None:
    """Its draws may be a network's output for a parameter the dataset lacks, here with one NaN or
    infinite draw, and pass without a warning.
    """
    draws = DRAWS.copy()
    draws[2, 7, 1] = value
    absent = np.zeros((5, 3), dtype=bool)  # (b, p)
    absent[2, 1] = True
    lower, upper = summaries.measure_intervals(draws, 0.9, WEIGHTS, absent)
    np.testing.assert_array_equal(np.isnan(lower), absent)
    np.testing.assert_array_equal(np.isnan(upper), absent)
