"""The marginals module's seams: the bias, the sigma ratio, W1 and the PIT distance,
each on a candidate's draws against a reference's draws, and the correlation across datasets.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.stats import wasserstein_distance

from bayesvet import utils
from bayesvet.agreement import marginals

FIXTURES = Path(__file__).parent.parent / 'fixtures'

# four draws of two parameters, the second twice the first
REFERENCE = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])  # (s', p)
# the reference's SDs with ddof=1, worked by hand: 0, 1, 2, 3 has squared deviations 5 over 3
SDS = np.sqrt([5 / 3, 20 / 3])  # (p,)

SHIFTS = [
    pytest.param(0.0, id='unshifted'),
    pytest.param(0.5, id='half an SD up'),
    pytest.param(-2.0, id='two SDs down'),
]


def _shifted(delta: float) -> np.ndarray:
    """The reference twice over, shifted by `delta` reference SDs,
    so the candidate holds more draws than the reference.
    """
    return np.tile(REFERENCE, (2, 1)) + delta * SDS  # (2s', p)


@pytest.mark.parametrize('delta', SHIFTS)
def test_a_shift_by_delta_reference_sds_gives_a_bias_of_delta(delta: float) -> None:
    bias = marginals.bias(_shifted(delta)[None], REFERENCE[None])
    assert bias[0] == pytest.approx([delta, delta])


@pytest.mark.parametrize('delta', SHIFTS)
def test_a_shift_by_delta_reference_sds_gives_a_w1_of_its_size(delta: float) -> None:
    """The reference twice over has the reference's distribution, so only the shift moves mass."""
    distance = marginals.w1_distance(_shifted(delta)[None], REFERENCE[None])
    assert distance[0] == pytest.approx([abs(delta), abs(delta)])


SIZES = [
    pytest.param(11, 11, False, id='equal sizes'),
    pytest.param(7, 11, False, id='coprime sizes'),
    pytest.param(11, 7, False, id='a candidate larger than the reference'),
    pytest.param(6, 9, False, id='sizes of a common factor'),
    pytest.param(5, 20, False, id='a reference a multiple of the candidate, as 1,000 and 4,000'),
    pytest.param(30, 45, True, id='ties within and across the samples'),
]


def _measure_w1_with_scipy(
    candidate: np.ndarray, reference: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Scipy's W1 of each dataset and parameter in reference SDs."""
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
    return distances / np.std(reference, axis=1, ddof=1)  # (b, p)


def _draw_sizes(s_candidate: int, s_reference: int, tied: bool) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of 2 datasets of 3 parameters, rounded to integers if `tied`."""
    rng = np.random.default_rng(0)
    candidate = rng.normal(0.5, 2.0, size=(2, s_candidate, 3))  # (b, s, p)
    reference = rng.normal(0.0, 1.0, size=(2, s_reference, 3))  # (b, s', p)
    if tied:
        return np.round(candidate), np.round(reference)
    return candidate, reference


def _draw_weights(s_candidate: int) -> np.ndarray:
    """Unequal weights of the candidate's draws in 2 datasets, the first draw's 0."""
    weights = np.random.default_rng(1).exponential(size=(2, s_candidate))  # (b, s)
    weights[:, 0] = 0.0
    return weights


WEIGHTED = [pytest.param(False, id='unweighted'), pytest.param(True, id='weighted')]


@pytest.mark.parametrize('weighted', WEIGHTED)
@pytest.mark.parametrize(('s_candidate', 's_reference', 'tied'), SIZES)
def test_w1_matches_scipys_distance_per_dataset_and_parameter(
    s_candidate: int, s_reference: int, tied: bool, weighted: bool
) -> None:
    """W1 reads the quantile functions without weights, whose steps differ from scipy's CDFs where
    the sizes differ or draws tie, and the ECDFs over the pooled draws with weights.
    So both paths must agree with scipy at those sizes and ties, the weighted one under unequal
    weights and a weight of 0.
    """
    candidate, reference = _draw_sizes(s_candidate, s_reference, tied)
    weights = _draw_weights(s_candidate) if weighted else None  # (b, s)
    distances = marginals.w1_distance(candidate, reference, weights)
    expected = _measure_w1_with_scipy(candidate, reference, weights)
    np.testing.assert_allclose(distances, expected, rtol=1e-12)


def _draw_pairs() -> tuple[np.ndarray, np.ndarray]:
    """A candidate of 7 draws and a reference of 11 draws of 2 datasets of 5 parameters, 18 values
    a pair of a dataset and a parameter.
    """
    rng = np.random.default_rng(1)
    return rng.normal(size=(2, 7, 5)), rng.normal(size=(2, 11, 5))  # (b, s, p), (b, s', p)


@pytest.mark.parametrize('weighted', WEIGHTED)
def test_chunks_of_pairs_give_the_w1_of_one_chunk(monkeypatch, weighted: bool) -> None:
    """Chunks of 2 of the 10 pairs give each pair the W1 it gets as one chunk,
    also in the chunk of the first dataset's last parameter and the second's first.
    """
    candidate, reference = _draw_pairs()
    weights = _draw_weights(7) if weighted else None  # (b, s)
    whole = marginals.w1_distance(candidate, reference, weights)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 40)
    chunked = marginals.w1_distance(candidate, reference, weights)
    np.testing.assert_array_equal(chunked, whole)


@pytest.mark.parametrize('weighted', WEIGHTED)
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_w1_refuses_a_non_finite_draw_in_a_later_chunk(
    monkeypatch, value: float, weighted: bool
) -> None:
    """Chunks of 2 of the 10 pairs put the second dataset's last parameter in the fifth chunk.
    With weights, the draw's weight is 0, which still refuses it.
    """
    candidate, reference = _draw_pairs()
    candidate[1, 3, 4] = value
    weights = _draw_weights(7) if weighted else None  # (b, s)
    if weighted:
        weights[1, 3] = 0.0
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 40)
    with pytest.raises(ValueError, match='not finite'):
        marginals.w1_distance(candidate, reference, weights)


SCALES = [
    pytest.param(REFERENCE, 1.0, id='equal samples'),
    pytest.param(0.5 * REFERENCE, 0.5, id='half as wide'),
    pytest.param(3 * REFERENCE, 3.0, id='three times as wide'),
    pytest.param(
        np.tile(REFERENCE, (2, 1)),
        np.sqrt(6 / 7),
        id='the reference twice over: with ddof=1 its variance is 10/7, not 5/3',
    ),
]


@pytest.mark.parametrize(('candidate', 'expected'), SCALES)
def test_the_sigma_ratio_is_the_scale_of_the_candidate_against_the_reference(
    candidate: np.ndarray, expected: float
) -> None:
    ratio = marginals.sigma_ratio(candidate[None], REFERENCE[None])
    assert ratio[0] == pytest.approx([expected, expected])


# worked by hand: a reference draw's PIT is the share of the candidate's draws below it,
# a tie counting half, and the distance is the area between the PITs' distribution
# function and the diagonal
WORKED_PIT_DISTANCES = [
    pytest.param(
        [1.0, 2.0, 3.0, 4.0], [2.0, 5.0], 13 / 64, id='a tie: PITs 3/8 and 1, area 9/128 + 17/128'
    ),
    pytest.param(
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        1 / 16,
        id='equal samples: PITs 1/8, 3/8, 5/8, 7/8, area 1/16, so 1/(4s) and not 0',
    ),
    pytest.param(
        [0.0, 1.0], [2.0, 3.0], 1 / 2, id='disjoint, the reference above: PITs 1, area 1/2'
    ),
    pytest.param(
        [2.0, 3.0], [0.0, 1.0], 1 / 2, id='disjoint, the reference below: PITs 0, area 1/2'
    ),
    pytest.param(
        [1.0, 2.0, 3.0, 4.0], [2.0], 17 / 64, id='one reference draw: PIT 3/8, area 9/128 + 25/128'
    ),
]


@pytest.mark.parametrize(('candidate', 'reference', 'expected'), WORKED_PIT_DISTANCES)
def test_the_pit_distance_is_the_area_between_the_pits_distribution_and_the_diagonal(
    candidate: list[float], reference: list[float], expected: float
) -> None:
    distance = marginals.pit_distance(
        np.array(candidate)[None, :, None], np.array(reference)[None, :, None]
    )
    assert distance[0] == pytest.approx([expected])


@st.composite
def _samples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of one dataset, 1 to 20 whole numbers on 1 to 3 parameters,
    so ties are common.
    """
    p = draw(st.integers(1, 3))
    values = st.integers(-10, 10).map(float)
    candidate = draw(arrays(np.float64, (1, draw(st.integers(1, 20)), p), elements=values))
    reference = draw(arrays(np.float64, (1, draw(st.integers(1, 20)), p), elements=values))
    return candidate, reference


# strictly increasing maps that keep distinct whole numbers apart in floating point
MONOTONE = st.sampled_from([np.exp, np.cbrt, np.arctan])


@given(samples=_samples(), transform=MONOTONE)
def test_a_monotone_transform_leaves_the_pit_distance_unchanged(
    samples: tuple[np.ndarray, np.ndarray], transform: np.ufunc
) -> None:
    """The PITs depend only on the order of the draws, ties included."""
    candidate, reference = samples
    before = marginals.pit_distance(candidate, reference)
    after = marginals.pit_distance(transform(candidate), transform(reference))
    np.testing.assert_array_equal(after, before)


@st.composite
def _distinct_samples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of one dataset and one parameter, 2 to 40 draws between them,
    no two equal.
    """
    pooled = draw(st.lists(st.integers(-100, 100), min_size=2, max_size=40, unique=True))
    s = draw(st.integers(1, len(pooled) - 1))
    draws = np.array(pooled, dtype=float)[None, :, None]  # (1, s + s', 1)
    return draws[:, :s], draws[:, s:]


@given(samples=_distinct_samples())
def test_the_pit_distance_is_symmetric_in_samples_without_ties(
    samples: tuple[np.ndarray, np.ndarray],
) -> None:
    """Ranking either sample among the other traces one path through the pooled order,
    so without ties both directions enclose the same area with the diagonal.
    """
    candidate, reference = samples
    forward = marginals.pit_distance(candidate, reference)
    backward = marginals.pit_distance(reference, candidate)
    np.testing.assert_allclose(forward, backward, rtol=0, atol=1e-12)


def _load_forms_samples() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The stored posteriors, one with an absent parameter, and C2ST's samples, whose draws tie,
    each with the forms experiment's PIT distances (fixtures/pit.py).
    """
    stored = np.load(FIXTURES / 'stored.npz')
    samples = np.load(FIXTURES / 'c2st.npz')
    pit = np.load(FIXTURES / 'pit.npz')
    return [
        (stored['draws'], stored['reference'], pit['posteriors']),
        (samples['candidate'][None], samples['reference'][None], pit['samples']),
    ]


def test_the_pit_distance_matches_the_forms_experiments_on_each_dataset() -> None:
    """The forms experiment scored these samples once with its own PIT distance, so its verdicts
    on the PIT distance hold for this one.
    Its PIT distance is twice the area, a factor that scales each score and its null alike.
    """
    for candidate, reference, twice in _load_forms_samples():
        distances = marginals.pit_distance(candidate, reference)
        np.testing.assert_allclose(distances, twice / 2, rtol=1e-12)


def test_integer_weights_give_the_pit_distance_of_draws_repeated_that_often() -> None:
    """A weight of k counts its draw k times, so integer weights pin what unequal weights mean.
    The draws are rounded to one decimal, so some tie within and across the samples.
    """
    rng = np.random.default_rng(24)
    candidate = rng.normal(size=(2, 9, 2)).round(1)  # (b, s, p)
    reference = rng.normal(size=(2, 13, 2)).round(1)  # (b, s', p)
    counts = rng.integers(1, 4, size=(2, 9))  # (b, s)
    distances = marginals.pit_distance(candidate, reference, counts.astype(float))
    for dataset in range(2):
        repeated = np.repeat(candidate[dataset], counts[dataset], axis=0)  # (Σ counts, p)
        alone = marginals.pit_distance(repeated[None], reference[dataset : dataset + 1])
        np.testing.assert_allclose(distances[dataset], alone[0], rtol=1e-12)


Metric = Callable[..., np.ndarray]

# the metrics per parameter that divide by the reference's SD, all three since release 0.1.0
SD_BASED = [
    pytest.param(marginals.bias, id='bias'),
    pytest.param(marginals.sigma_ratio, id='sigma ratio'),
    pytest.param(marginals.w1_distance, id='W1'),
]
PER_PARAMETER = [*SD_BASED, pytest.param(marginals.pit_distance, id='PIT distance')]
MARGINALS = [*PER_PARAMETER, pytest.param(marginals.correlation, id='correlation')]


def _spoiled(value: float) -> np.ndarray:
    """The reference with one draw of the second parameter set to `value`."""
    spoiled = REFERENCE.copy()
    spoiled[1, 1] = value
    return spoiled


NON_FINITE = [
    pytest.param(_spoiled(np.nan)[None], REFERENCE[None], id='a missing draw of the candidate'),
    pytest.param(REFERENCE[None], _spoiled(-np.inf)[None], id='an infinite draw of the reference'),
]


@pytest.mark.parametrize('weighted', WEIGHTED)
@pytest.mark.parametrize('metric', PER_PARAMETER)
@pytest.mark.parametrize(('candidate', 'reference'), NON_FINITE)
def test_the_metrics_per_parameter_refuse_a_non_finite_draw(
    metric: Metric,
    candidate: np.ndarray,
    reference: np.ndarray,
    weighted: bool,
) -> None:
    """A failed sampler's NaN or infinity yields no score."""
    weights = np.ones((1, 4)) if weighted else None  # (b, s)
    with pytest.raises(ValueError, match='is not finite'):
        metric(candidate, reference, weights)


@pytest.mark.parametrize('metric', SD_BASED)
def test_the_metrics_per_parameter_refuse_a_reference_of_one_draw(
    metric: Metric,
) -> None:
    """One draw leaves no SD with ddof=1, which these metrics divide by.
    The PIT distance needs none, so it scores one reference draw.
    """
    with pytest.raises(ValueError, match='leaves no SD'):
        metric(REFERENCE[None], REFERENCE[None, :1])


MISMATCHED = [
    pytest.param(
        REFERENCE[None, :, :1], REFERENCE[None], 'parameters', id='a candidate of one parameter'
    ),
    pytest.param(
        REFERENCE[None], REFERENCE[None, :, :1], 'parameters', id='a reference of one parameter'
    ),
    pytest.param(
        np.stack([REFERENCE, REFERENCE]), REFERENCE[None], 'datasets', id='a candidate of two'
    ),
    pytest.param(
        REFERENCE[None], np.stack([REFERENCE, REFERENCE]), 'datasets', id='a reference of two'
    ),
]


@pytest.mark.parametrize('metric', MARGINALS)
@pytest.mark.parametrize(('candidate', 'reference', 'counted'), MISMATCHED)
def test_the_marginal_metrics_refuse_samples_of_different_datasets_or_parameters(
    metric: Metric,
    candidate: np.ndarray,
    reference: np.ndarray,
    counted: str,
) -> None:
    """Numpy would score the one dataset or parameter against each of the other sample's,
    which a mismatched slice would return unnoticed.
    """
    with pytest.raises(ValueError, match=f'different numbers of {counted}'):
        metric(candidate, reference)


INVALID_WEIGHTS = [
    pytest.param(np.ones((1, 3)), 'weights of shape', id='weights of another shape'),
    pytest.param(np.array([[-1.0] + [1.0] * 7]), 'negative', id='a negative weight'),
]


@pytest.mark.parametrize('metric', PER_PARAMETER)
@pytest.mark.parametrize(('weights', 'message'), INVALID_WEIGHTS)
def test_the_metrics_per_parameter_refuse_invalid_weights(
    metric: Metric, weights: np.ndarray, message: str
) -> None:
    """The candidate's 8 draws need 8 weights, none negative."""
    candidate = np.tile(REFERENCE, (2, 1))[None]  # (1, 2s', p)
    with pytest.raises(ValueError, match=message):
        metric(candidate, REFERENCE[None], weights)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_metrics_per_parameter_return_their_stored_numbers(
    metric: Metric,
) -> None:
    """Release 0.1.0 scored C2ST's stored samples once (fixtures/stored.py), and release 0.6.0
    the PIT distance's, so a change of their numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    scores = metric(samples['candidate'][None], samples['reference'][None])
    assert scores[0] == pytest.approx(stored[metric.__name__], rel=1e-12)


def _draw_batch() -> tuple[np.ndarray, np.ndarray]:
    """A candidate of 20 draws and a reference of 30 draws of 3 datasets of 2 parameters."""
    rng = np.random.default_rng(20)
    return rng.normal(size=(3, 20, 2)), rng.normal(size=(3, 30, 2))  # (b, s, p), (b, s', p)


@pytest.mark.parametrize('metric', MARGINALS)
def test_weights_of_0_drop_their_draws_from_the_marginal_metrics(metric: Metric) -> None:
    """The kept draws' weights differ, so the scores are the unweighted ones only if the weights
    of 0 drop their draws and the others count equally after normalization.
    """
    candidate, reference = _draw_batch()
    weights = np.full((3, 20), 2.0)  # (b, s)
    weights[:, 12:] = 0.0
    weights[1] = 5.0 * weights[1]
    scores = metric(candidate, reference, weights)
    np.testing.assert_allclose(scores, metric(candidate[:, :12], reference), rtol=1e-12)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_weights_scaled_by_a_constant_keep_the_metrics_per_parameter(metric: Metric) -> None:
    candidate, reference = _draw_batch()
    weights = np.random.default_rng(21).exponential(size=(3, 20))  # (b, s)
    scores = metric(candidate, reference, weights)
    np.testing.assert_allclose(metric(candidate, reference, 7.0 * weights), scores, rtol=1e-12)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_each_dataset_of_a_batch_scores_as_it_does_alone(metric: Metric) -> None:
    candidate, reference = _draw_batch()
    weights = np.random.default_rng(22).exponential(size=(3, 20))  # (b, s)
    scores = metric(candidate, reference, weights)
    for dataset in range(3):
        alone = metric(
            candidate[dataset : dataset + 1],
            reference[dataset : dataset + 1],
            weights[dataset : dataset + 1],
        )
        np.testing.assert_allclose(scores[dataset], alone[0], rtol=1e-12)


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('weighted', WEIGHTED)
@pytest.mark.parametrize('value', [0.0, np.nan, np.inf])
@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_an_absent_parameter_scores_nan_whatever_the_candidate_holds_there(
    metric: Metric, value: float, weighted: bool
) -> None:
    """A padded batch marks a parameter absent from a dataset by a reference that is NaN in
    every draw, while a method's padded output may hold anything there, without a warning.
    """
    candidate, reference = _draw_batch()
    weights = np.random.default_rng(23).exponential(size=(3, 20)) if weighted else None  # (b, s)
    scores = metric(candidate, reference, weights)
    padded_candidate, padded_reference = candidate.copy(), reference.copy()
    padded_candidate[1, :, 0] = value
    padded_reference[1, :, 0] = np.nan
    padded = metric(padded_candidate, padded_reference, weights)
    expected = scores.copy()
    expected[1, 0] = np.nan
    np.testing.assert_array_equal(padded, expected)


def _surround(means: np.ndarray, offsets: list[float]) -> np.ndarray:
    """Draws at `offsets` around each posterior's mean, which they leave unchanged."""
    return means[:, None, :] + np.array(offsets)[None, :, None]  # (b, s, p)


def test_a_candidate_whose_means_equal_the_references_gives_a_correlation_of_1() -> None:
    means = np.random.default_rng(15).standard_normal((6, 2))  # (b, p)
    candidate = _surround(means, [-2.0, 2.0])
    reference = _surround(means, [-1.0, 0.0, 1.0])
    assert marginals.correlation(candidate, reference) == pytest.approx([1.0, 1.0])


def test_a_dataset_whose_reference_draws_are_all_nan_drops_out_of_the_correlation() -> None:
    """The candidate's draws in that dataset are finite, as a network's output, and not read."""
    rng = np.random.default_rng(16)
    candidate = rng.standard_normal((5, 20, 3))  # (b, s, p)
    reference = rng.standard_normal((5, 30, 3))  # (b, s', p)
    absent = reference.copy()
    absent[1, :, 2] = np.nan
    correlations = marginals.correlation(candidate, absent)
    held = [0, 2, 3, 4]
    expected = marginals.correlation(candidate[held], reference[held])
    np.testing.assert_allclose(correlations[2], expected[2])
    np.testing.assert_allclose(correlations[:2], marginals.correlation(candidate, reference)[:2])


@pytest.mark.filterwarnings('error')
def test_a_parameter_in_fewer_than_2_datasets_gets_a_nan_correlation_without_a_warning() -> None:
    """A padded batch often holds a parameter in 1 dataset or none, where r is undefined."""
    rng = np.random.default_rng(17)
    candidate = rng.standard_normal((2, 20, 3))  # (b, s, p)
    reference = rng.standard_normal((2, 30, 3))  # (b, s', p)
    reference[0, :, 1] = np.nan
    reference[:, :, 2] = np.nan
    correlations = marginals.correlation(candidate, reference)
    np.testing.assert_array_equal(np.isnan(correlations), [False, True, True])


WEIGHTINGS = [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]


@pytest.mark.parametrize('suffix', WEIGHTINGS)
def test_the_correlation_returns_its_stored_numbers(suffix: str) -> None:
    """Release 0.2.0 scored the stored posteriors against their reference once
    (fixtures/stored.py), so a change of its numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    weights = stored['weights'] if suffix else None
    correlations = marginals.correlation(stored['draws'], stored['reference'], weights)
    expected = stored[f'correlation{suffix}']
    np.testing.assert_allclose(correlations, expected, rtol=1e-12)


@pytest.mark.parametrize('suffix', WEIGHTINGS)
@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_metrics_per_parameter_return_their_stored_numbers_on_the_posteriors(
    metric: Metric, suffix: str
) -> None:
    """Release 0.5.0 scored the stored posteriors, one with an absent parameter, against their
    reference once (fixtures/stored.py), and release 0.6.0 the PIT distance's,
    so a change of their numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    weights = stored['weights'] if suffix else None
    scores = metric(stored['draws'], stored['reference'], weights)
    expected = stored[f'agreement_{metric.__name__}{suffix}']
    np.testing.assert_allclose(scores, expected, rtol=1e-12)


def _spoil_datasets(where: str, draw: int, value: float) -> tuple[np.ndarray, np.ndarray]:
    """A candidate's and a reference's draws of 5 datasets with draw `draw` of `where` set to
    `value`, while the reference holds every parameter.
    """
    rng = np.random.default_rng(17)
    samples = {
        'candidate': rng.standard_normal((5, 20, 3)),
        'reference': rng.standard_normal((5, 30, 3)),
    }
    samples[where][0, draw, 0] = value
    return samples['candidate'], samples['reference']


@pytest.mark.parametrize(
    ('where', 'draw', 'value'),
    [
        pytest.param('candidate', 0, np.nan, id='a missing draw of the candidate'),
        pytest.param('reference', 0, np.nan, id='a missing first reference draw, read in full'),
        pytest.param('reference', 1, np.nan, id='a missing later reference draw, not shortlisted'),
        pytest.param('reference', 0, -np.inf, id='an infinite draw of the reference'),
    ],
)
def test_the_correlation_refuses_a_non_finite_draw_of_a_present_parameter(
    where: str, draw: int, value: float
) -> None:
    """A failed sampler's NaN or infinity yields no score.
    The absent parameters are shortlisted by their first reference draw, so a NaN in a later one
    must still be refused.
    """
    with pytest.raises(ValueError, match='is not finite'):
        marginals.correlation(*_spoil_datasets(where, draw, value))
