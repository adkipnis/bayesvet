"""The marginals module's seams: the mean difference, the sigma ratio and W1, each on a
candidate's draws against a reference's draws, and the correlation across datasets.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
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
def test_a_shift_by_delta_reference_sds_gives_a_mean_difference_of_delta(delta: float) -> None:
    difference = marginals.mean_difference(_shifted(delta), REFERENCE)
    assert difference == pytest.approx([delta, delta])


@pytest.mark.parametrize('delta', SHIFTS)
def test_a_shift_by_delta_reference_sds_gives_a_w1_of_its_size(delta: float) -> None:
    """The reference twice over has the reference's distribution, so only the shift moves mass."""
    distance = marginals.wasserstein(_shifted(delta), REFERENCE)
    assert distance == pytest.approx([abs(delta), abs(delta)])


SIZES = [
    pytest.param(11, 11, False, id='equal sizes'),
    pytest.param(7, 11, False, id='coprime sizes'),
    pytest.param(11, 7, False, id='a candidate larger than the reference'),
    pytest.param(6, 9, False, id='sizes of a common factor'),
    pytest.param(5, 20, False, id='a reference a multiple of the candidate, as 1,000 and 4,000'),
    pytest.param(30, 45, True, id='ties within and across the samples'),
]


def _measure_w1_with_scipy(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scipy's W1 of each parameter in reference SDs."""
    pairs = zip(candidate.T, reference.T, strict=True)
    distances = np.array([wasserstein_distance(c, r) for c, r in pairs])  # (p,)
    return distances / np.std(reference, axis=0, ddof=1)  # (p,)


@pytest.mark.parametrize(('s_candidate', 's_reference', 'tied'), SIZES)
def test_w1_matches_scipys_distance_per_parameter(
    s_candidate: int, s_reference: int, tied: bool
) -> None:
    """W1 reads the quantile functions, whose steps differ from scipy's CDFs where the sizes
    differ or draws tie, so it must agree with scipy at those sizes and ties.
    """
    rng = np.random.default_rng(0)
    candidate = rng.normal(0.5, 2.0, size=(s_candidate, 3))  # (s, p)
    reference = rng.normal(0.0, 1.0, size=(s_reference, 3))  # (s', p)
    if tied:
        candidate, reference = np.round(candidate), np.round(reference)
    distances = marginals.wasserstein(candidate, reference)
    assert distances == pytest.approx(_measure_w1_with_scipy(candidate, reference), rel=1e-12)


def _draw_columns() -> tuple[np.ndarray, np.ndarray]:
    """A candidate of 7 draws and a reference of 11 draws of 5 parameters, 18 values a column."""
    rng = np.random.default_rng(1)
    return rng.normal(size=(7, 5)), rng.normal(size=(11, 5))  # (s, p), (s', p)


def test_chunks_of_parameters_give_the_w1_of_one_chunk(monkeypatch) -> None:
    """Chunks of 2 of the 5 parameters give each parameter the W1 it gets as one chunk."""
    candidate, reference = _draw_columns()
    whole = marginals.wasserstein(candidate, reference)
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 40)
    chunked = marginals.wasserstein(candidate, reference)
    np.testing.assert_array_equal(chunked, whole)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_w1_refuses_a_non_finite_draw_in_a_later_chunk(monkeypatch, value: float) -> None:
    """Chunks of 2 of the 5 parameters put parameter 4 in the third chunk."""
    candidate, reference = _draw_columns()
    candidate[3, 4] = value
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 40)
    with pytest.raises(ValueError, match='not finite'):
        marginals.wasserstein(candidate, reference)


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
    ratio = marginals.sigma_ratio(candidate, REFERENCE)
    assert ratio == pytest.approx([expected, expected])


PER_PARAMETER = [
    pytest.param(marginals.mean_difference, id='mean difference'),
    pytest.param(marginals.sigma_ratio, id='sigma ratio'),
    pytest.param(marginals.wasserstein, id='W1'),
]


def _spoiled(value: float) -> np.ndarray:
    """The reference with one draw of the second parameter set to `value`."""
    spoiled = REFERENCE.copy()
    spoiled[1, 1] = value
    return spoiled


NON_FINITE = [
    pytest.param(_spoiled(np.nan), REFERENCE, id='a missing draw of the candidate'),
    pytest.param(REFERENCE, _spoiled(-np.inf), id='an infinite draw of the reference'),
]


@pytest.mark.parametrize('metric', PER_PARAMETER)
@pytest.mark.parametrize(('candidate', 'reference'), NON_FINITE)
def test_the_metrics_per_parameter_refuse_a_non_finite_draw(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
    candidate: np.ndarray,
    reference: np.ndarray,
) -> None:
    """A failed sampler's NaN or infinity yields no score."""
    with pytest.raises(ValueError, match='is not finite'):
        metric(candidate, reference)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_metrics_per_parameter_refuse_a_reference_of_one_draw(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> None:
    """One draw leaves no SD with ddof=1, which every metric per parameter divides by."""
    with pytest.raises(ValueError, match='leaves no SD'):
        metric(REFERENCE, REFERENCE[:1])


ONE_PARAMETER = [
    pytest.param(REFERENCE[:, :1], REFERENCE, id='a candidate of one parameter'),
    pytest.param(REFERENCE, REFERENCE[:, :1], id='a reference of one parameter'),
]


@pytest.mark.parametrize('metric', PER_PARAMETER)
@pytest.mark.parametrize(('candidate', 'reference'), ONE_PARAMETER)
def test_the_metrics_per_parameter_refuse_samples_of_different_parameters(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
    candidate: np.ndarray,
    reference: np.ndarray,
) -> None:
    """Numpy would score the one parameter against each of the other sample's,
    which a mismatched slice would return unnoticed.
    """
    with pytest.raises(ValueError, match='different numbers of parameters'):
        metric(candidate, reference)


@pytest.mark.parametrize('metric', PER_PARAMETER)
def test_the_metrics_per_parameter_return_their_stored_numbers(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> None:
    """Release 0.1.0 scored C2ST's stored samples once (fixtures/stored.py),
    so a change of its numbers fails before a minor release.
    Sums differ between CPUs only in their last digits.
    """
    samples = np.load(FIXTURES / 'c2st.npz')
    stored = np.load(FIXTURES / 'stored.npz')
    scores = metric(samples['candidate'], samples['reference'])
    assert scores == pytest.approx(stored[metric.__name__], rel=1e-12)


def _surround(means: np.ndarray, offsets: list[float]) -> np.ndarray:
    """Draws at `offsets` around each posterior's mean, which they leave unchanged."""
    return means[:, None, :] + np.array(offsets)[None, :, None]  # (b, s, p)


def test_a_candidate_whose_means_equal_the_references_gives_a_correlation_of_1() -> None:
    means = np.random.default_rng(15).standard_normal((6, 2))  # (b, p)
    candidate = _surround(means, [-2.0, 2.0])
    reference = _surround(means, [-1.0, 0.0, 1.0])
    assert marginals.correlation(candidate, reference) == pytest.approx([1.0, 1.0])


def test_weights_of_0_drop_their_draws_from_the_correlation() -> None:
    """Equal weights would give the unweighted means too, so only dropped draws show that the
    correlation passes the candidate's weights on.
    """
    rng = np.random.default_rng(18)
    candidate = rng.standard_normal((5, 20, 3))  # (b, s, p)
    reference = rng.standard_normal((5, 30, 3))  # (b, s', p)
    weights = np.ones((5, 20))  # (b, s)
    weights[:, 10:] = 0.0
    kept = marginals.correlation(candidate[:, :10], reference)
    np.testing.assert_allclose(marginals.correlation(candidate, reference, weights), kept)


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


@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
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
