"""The utils module's seams: each posterior's weighted mean and SD, the weights and draws it
refuses, and the absent parameters it finds in draws.
"""

from __future__ import annotations

import numpy as np
import pytest

from bayesvet import utils


@pytest.mark.parametrize(
    'weights',
    [pytest.param(None, id='unweighted'), pytest.param(np.full((4, 20), 0.3), id='equal weights')],
)
def test_the_moments_match_numpys_mean_and_sd_with_ddof_1(weights) -> None:
    draws = np.random.default_rng(0).standard_normal((4, 20, 3))  # (b, s, p)
    means, sds = utils.measure_moments(draws, weights)
    np.testing.assert_allclose(means, draws.mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(sds, draws.std(axis=1, ddof=1), rtol=1e-12)


def test_the_unweighted_mean_of_a_count_is_an_exact_share() -> None:
    """Three 1s among ten draws average to 0.3, as numpy's mean gives it,
    where ten weights of 0.1 would sum them to 0.30000000000000004.
    """
    draws = np.array([[[1.0]] * 3 + [[0.0]] * 7])  # (b, s, p)
    assert utils.measure_mean(draws)[0, 0] == 0.3


def test_the_weighted_mean_and_sd_of_four_draws_match_their_values_worked_by_hand() -> None:
    """Draws 0, 1, 2, 3 weighted 0.1 to 0.4 have the mean 0.2 + 0.6 + 1.2 = 2 and the weighted sum
    of squares 0.4 + 0.2 + 0 + 0.4 = 1, which over 1 - Σw² = 0.7 gives the variance 1/0.7.
    The denominator 1 - 1/s of ddof=1 would give 1/0.75.
    """
    draws = np.array([[[0.0], [1.0], [2.0], [3.0]]])  # (b, s, p)
    weights = np.array([[0.1, 0.2, 0.3, 0.4]])  # (b, s)
    assert utils.measure_mean(draws, weights) == pytest.approx(np.array([[2.0]]))
    _, sds = utils.measure_moments(draws, weights)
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
        utils.measure_mean(draws, weights)


def test_a_posterior_of_one_draw_has_no_sd_and_raises() -> None:
    """Its SD with ddof=1 is NaN, which would read as an absent parameter."""
    draws = np.zeros((1, 1, 1))  # (b, s, p)
    with pytest.raises(ValueError, match='one draw'):
        utils.measure_moments(draws)


def test_weights_that_lack_a_leading_axis_of_the_draws_raise() -> None:
    """Weights per dataset beside draws per group would broadcast against the groups,
    and with as many groups as datasets they would give a wrong mean without an error.
    """
    draws = np.zeros((3, 3, 4, 1))  # (b, m, s, p)
    weights = np.ones((3, 4))  # (b, s)
    with pytest.raises(ValueError, match='shape'):
        utils.measure_mean(draws, weights)


def test_draws_of_groups_give_the_sds_of_their_reshape_to_one_posterior_per_group() -> None:
    """The mean and SD read the draws on axis -2, so (b, m, s, p) draws of m groups per dataset
    need no reshape to (b × m, s, p).
    """
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((2, 3, 20, 2))  # (b, m, s, p)
    weights = rng.random((2, 3, 20))  # (b, m, s)
    _, sds = utils.measure_moments(draws, weights)  # (b, m, p)
    _, flat = utils.measure_moments(draws.reshape(6, 20, 2), weights.reshape(6, 20))  # (b × m, p)
    np.testing.assert_array_equal(sds, flat.reshape(2, 3, 2))


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(np.nan, id='NaN'),
        pytest.param(np.inf, id='+inf'),
        pytest.param(-np.inf, id='-inf'),
    ],
)
def test_a_non_finite_draw_of_a_present_parameter_raises(value: float) -> None:
    """`refuse_invalid` reads each posterior's sum, which any of them makes non-finite."""
    draws = np.zeros((1, 3, 2))  # (b, s, p)
    draws[0, 1, 0] = value
    ground_truth = np.zeros((1, 2))  # (b, p)
    with pytest.raises(ValueError, match='not finite'):
        utils.refuse_invalid(draws, ground_truth)


# =====================================================================================
# chunks
# =====================================================================================

DRAWS = np.random.default_rng(1).standard_normal((5, 20, 3))  # (b, s, p)
WEIGHTS = np.random.default_rng(2).uniform(0.5, 1.5, size=(5, 20))  # (b, s)
MOMENTS = [
    pytest.param(utils.measure_mean, id='the mean'),
    pytest.param(utils.measure_moments, id='the mean and SD'),
]


@pytest.mark.parametrize('measure', MOMENTS)
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_a_non_finite_draw_in_a_later_chunk_raises(monkeypatch, measure, value: float) -> None:
    """Chunks of 2 of the 5 datasets put dataset 4 in the third chunk."""
    draws = DRAWS.copy()
    draws[4, 7, 1] = value
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    with pytest.raises(ValueError, match='not finite'):
        measure(draws, WEIGHTS)


@pytest.mark.parametrize(
    'weights', [pytest.param(None, id='unweighted'), pytest.param(WEIGHTS, id='weighted')]
)
def test_chunks_of_datasets_give_the_moments_of_one_chunk(monkeypatch, weights) -> None:
    """Chunks of 2 of the 5 datasets give each posterior the moments it gets as one chunk."""
    whole = utils.measure_moments(DRAWS, weights)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    chunked = utils.measure_moments(DRAWS, weights)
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
    means, sds = utils.measure_moments(np.zeros(shape))
    assert means.shape == sds.shape == shape[:1] + shape[2:]


@pytest.mark.parametrize('measure', MOMENTS)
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


def test_chunks_of_shortlisted_parameters_find_the_absent_ones(monkeypatch) -> None:
    """Chunks of 1 of the 3 parameters whose first draw is NaN mark absent only the two whose every
    draw is NaN.
    """
    draws = DRAWS.copy()
    draws[0, :, 1] = np.nan
    draws[3, :, 2] = np.nan
    draws[4, 0, 0] = np.nan
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 20)
    expected = np.zeros((5, 3), dtype=bool)  # (b, p)
    expected[0, 1] = True
    expected[3, 2] = True
    np.testing.assert_array_equal(utils.find_absent_in_draws(draws), expected)
