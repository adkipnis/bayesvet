"""The summaries module's seams: each posterior's weighted mean, SD, central credible interval and
contraction, and the weights, draws and prior variances they refuse.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bayesvet import summaries, utils

FIXTURES = Path(__file__).parent / 'fixtures'

# =====================================================================================
# moments
# =====================================================================================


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


# =====================================================================================
# every summary
# =====================================================================================

DRAWS = np.random.default_rng(1).standard_normal((5, 20, 3))  # (b, s, p)
WEIGHTS = np.random.default_rng(2).uniform(0.5, 1.5, size=(5, 20))  # (b, s)


def _measure_interval_90(
    draws: np.ndarray, weights: np.ndarray | None = None, absent: np.ndarray | bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The 90% interval, called as the moments are."""
    return summaries.measure_intervals(draws, 0.9, weights, absent)


def _measure_contraction(
    draws: np.ndarray, weights: np.ndarray | None = None, absent: np.ndarray | bool = False
) -> np.ndarray:
    """The contraction under prior variances of 2, called as the moments are."""
    prior_variances = np.full(draws.shape[:-2] + draws.shape[-1:], 2.0)  # (..., p)
    return summaries.measure_contraction(draws, prior_variances, weights, absent)


SUMMARIES = [
    pytest.param(summaries.measure_mean, id='the mean'),
    pytest.param(summaries.measure_moments, id='the mean and SD'),
    pytest.param(_measure_interval_90, id='the interval'),
    pytest.param(_measure_contraction, id='the contraction'),
]


def _split_summaries(
    result: np.ndarray | tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, ...]:
    """The one or two arrays a summary returns."""
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.parametrize('measure', SUMMARIES)
def test_draws_of_groups_give_the_summaries_of_their_reshape_to_one_posterior_per_group(
    measure,
) -> None:
    """The summaries read the draws on axis -2, so (b, m, s, p) draws of m groups per dataset
    need no reshape to (b × m, s, p).
    """
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((2, 3, 20, 2))  # (b, m, s, p)
    weights = rng.random((2, 3, 20))  # (b, m, s)
    grouped = _split_summaries(measure(draws, weights))  # (b, m, p) each
    flat = _split_summaries(measure(draws.reshape(6, 20, 2), weights.reshape(6, 20)))
    for summary, reshaped in zip(grouped, flat, strict=True):
        np.testing.assert_array_equal(summary, reshaped.reshape(2, 3, 2))


@pytest.mark.parametrize('measure', SUMMARIES)
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_a_non_finite_draw_in_a_later_chunk_raises(monkeypatch, measure, value: float) -> None:
    """Chunks of 2 of the 5 datasets put dataset 4 in the third chunk."""
    draws = DRAWS.copy()
    draws[4, 7, 1] = value
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    with pytest.raises(ValueError, match='not finite'):
        measure(draws, WEIGHTS)


@pytest.mark.parametrize('measure', SUMMARIES)
@pytest.mark.parametrize(
    'weights', [pytest.param(None, id='unweighted'), pytest.param(WEIGHTS, id='weighted')]
)
def test_chunks_of_datasets_give_the_summaries_of_one_chunk(monkeypatch, measure, weights) -> None:
    """Chunks of 2 of the 5 datasets give each posterior the summaries it gets as one chunk."""
    whole = _split_summaries(measure(DRAWS, weights))
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 120)
    chunked = _split_summaries(measure(DRAWS, weights))
    for summary, expected in zip(chunked, whole, strict=True):
        np.testing.assert_array_equal(summary, expected)


@pytest.mark.parametrize('measure', SUMMARIES)
@pytest.mark.parametrize(
    'shape',
    [
        pytest.param((0, 20, 3), id='no datasets split into no chunk'),
        pytest.param((5, 20, 0), id='datasets of no values split into chunks'),
    ],
)
def test_an_empty_batch_gives_empty_summaries(measure, shape) -> None:
    """A batch of no datasets or no parameters gives empty summaries, not an error, as the moments
    did in 0.3.0.
    """
    for summary in _split_summaries(measure(np.zeros(shape))):
        assert summary.shape == shape[:1] + shape[2:]


@pytest.mark.parametrize('measure', SUMMARIES)
def test_a_nan_draw_of_weight_0_raises(measure) -> None:
    """A weight of 0 drops its draw from the summaries, but its NaN still marks a failed sampler."""
    draws = DRAWS.copy()
    draws[2, 7, 1] = np.nan
    weights = WEIGHTS.copy()
    weights[2, 7] = 0.0
    with pytest.raises(ValueError, match='not finite'):
        measure(draws, weights)


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('measure', SUMMARIES)
@pytest.mark.parametrize(
    'value',
    [
        pytest.param(0.0, id='finite'),
        pytest.param(np.nan, id='NaN'),
        pytest.param(np.inf, id='infinite'),
    ],
)
def test_an_absent_parameter_gets_nan_summaries(measure, value: float) -> None:
    """Its draws may be a network's output for a parameter the dataset lacks, here with one
    finite, NaN or infinite draw. They pass without a warning, and its summaries are NaN.
    """
    draws = DRAWS.copy()
    draws[2, 7, 1] = value
    absent = np.zeros((5, 3), dtype=bool)  # (b, p)
    absent[2, 1] = True
    for summary in _split_summaries(measure(draws, WEIGHTS, absent)):
        np.testing.assert_array_equal(np.isnan(summary), absent)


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


# =====================================================================================
# contraction
# =====================================================================================


@pytest.mark.parametrize(
    ('draws', 'prior_variances', 'contractions'),
    [
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[3.0], [5.0], [7.0]]]),
            np.array([[16.0], [8.0]]),
            [[3 / 4], [1 / 2]],
            id='SD 2 against the prior variances 16 and 8: 1 - 4/16 and 1 - 4/8',
        ),
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[1.0], [3.0], [5.0]]]),
            np.array([[1.0], [2.0]]),
            [[-3.0], [-1.0]],
            id='SD 2 wider than the prior SDs 1 and √2: 1 - 4/1 and 1 - 4/2 are negative',
        ),
    ],
)
def test_the_contraction_of_two_datasets_matches_its_values_worked_by_hand(
    draws: np.ndarray, prior_variances: np.ndarray, contractions: list
) -> None:
    """Each dataset has a prior variance of its own, since priors may differ across datasets."""
    contracted = summaries.measure_contraction(draws, prior_variances)
    assert contracted == pytest.approx(np.array(contractions))


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    'value',
    [
        pytest.param(0.0, id='a prior variance of 0, as a zero-padded array holds it'),
        pytest.param(-1.0, id='a negative prior variance'),
        pytest.param(np.inf, id='an infinite prior variance'),
    ],
)
def test_an_absent_parameter_gets_a_nan_contraction_whatever_its_prior_variance(
    value: float,
) -> None:
    """A padded batch may hold any prior variance for an absent parameter, which the contraction
    neither refuses nor divides into a number.
    """
    prior_variances = np.ones((5, 3))  # (b, p)
    prior_variances[1, 2] = value
    absent = np.zeros((5, 3), dtype=bool)  # (b, p)
    absent[1, 2] = True
    contractions = summaries.measure_contraction(DRAWS, prior_variances, absent=absent)
    assert np.isnan(contractions[1, 2])


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(0.0, id='a prior variance of 0'),
        pytest.param(-1.0, id='a negative prior variance'),
        pytest.param(np.nan, id='a NaN prior variance of a present parameter'),
        pytest.param(np.inf, id='an infinite prior variance, as of a half-Cauchy prior'),
    ],
)
def test_a_prior_variance_of_a_present_parameter_that_is_not_positive_and_finite_raises(
    value: float,
) -> None:
    prior_variances = np.ones((5, 3))  # (b, p)
    prior_variances[0, 0] = value
    with pytest.raises(ValueError, match='prior variance'):
        summaries.measure_contraction(DRAWS, prior_variances)


@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
def test_the_contraction_returns_its_stored_numbers(suffix: str) -> None:
    """Release 0.2.0 scored the stored posteriors once (fixtures/stored.py) with the contraction of
    correctness, which read the absent parameters off the ground truth. A change of its numbers
    fails before a minor release. Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    weights = stored['weights'] if suffix else None
    absent = np.isnan(stored['ground_truth'])  # (b, p)
    scores = summaries.measure_contraction(
        stored['draws'], stored['prior_variances'], weights, absent
    )
    expected = stored[f'correctness_contraction{suffix}']
    np.testing.assert_allclose(scores, expected, rtol=1e-12)
