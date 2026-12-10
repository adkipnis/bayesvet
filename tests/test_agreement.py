"""The agreement module's seams: the mean difference, the sigma ratio, W1 and C2ST,
each on a candidate's draws against a reference's draws.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from bayesvet import agreement

FIXTURES = Path(__file__).parent / 'fixtures'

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
    difference = agreement.mean_difference(_shifted(delta), REFERENCE)
    assert difference == pytest.approx([delta, delta])


@pytest.mark.parametrize('delta', SHIFTS)
def test_a_shift_by_delta_reference_sds_gives_a_w1_of_its_size(delta: float) -> None:
    """The reference twice over has the reference's distribution, so only the shift moves mass."""
    distance = agreement.wasserstein(_shifted(delta), REFERENCE)
    assert distance == pytest.approx([abs(delta), abs(delta)])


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
    ratio = agreement.sigma_ratio(candidate, REFERENCE)
    assert ratio == pytest.approx([expected, expected])


PER_PARAMETER = [
    pytest.param(agreement.mean_difference, id='mean difference'),
    pytest.param(agreement.sigma_ratio, id='sigma ratio'),
    pytest.param(agreement.wasserstein, id='W1'),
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


@st.composite
def _samples(
    draw: st.DrawFn, fewest_draws: int = 1, missing: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of `fewest_draws` to 20 whole numbers on 1 to 3 parameters,
    so ties are common, and NaN among them if `missing`.
    """
    p = draw(st.integers(1, 3))
    values = st.integers(-10, 10).map(float)
    if missing:
        values = values | st.just(np.nan)
    candidate = draw(arrays(np.float64, (draw(st.integers(fewest_draws, 20)), p), elements=values))
    reference = draw(arrays(np.float64, (draw(st.integers(fewest_draws, 20)), p), elements=values))
    return candidate, reference


# strictly increasing maps that keep distinct whole numbers apart in floating point
MONOTONE = st.sampled_from([np.exp, np.cbrt, np.arctan])


CLASSIFIERS = [
    pytest.param('forest', id='RF'),
    pytest.param('mlp', id='MLP'),
]


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_samples_disjoint_on_every_parameter_score_a_c2st_of_1(
    classifier: agreement.Classifier,
) -> None:
    """Every classifier ranks each reference draw above each candidate draw, at unequal sizes.
    A parameter on which the samples overlap would lower C2ST, since a tree may split on it alone.
    """
    rng = np.random.default_rng(0)
    candidate = rng.random((60, 2))  # (s, p)
    reference = rng.random((40, 2)) + 2.0  # (s', p)
    assert agreement.c2st(candidate, reference, rng, classifier) == 1.0


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_two_samples_of_one_distribution_score_a_c2st_near_half(
    classifier: agreement.Classifier,
) -> None:
    """Chance stays at 0.5 at unequal sizes,
    since the AUC compares each reference draw with each candidate draw.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((150, 3))  # (s, p)
    reference = rng.standard_normal((100, 3))  # (s', p)
    assert agreement.c2st(candidate, reference, rng, classifier) == pytest.approx(0.5, abs=0.1)


def test_the_mlp_detects_a_shift_at_unequal_sizes() -> None:
    """A shift of 1 SD allows an AUC of at most Φ(1/√2) ≈ 0.76, at four draws to one too."""
    rng = np.random.default_rng(8)
    candidate = rng.standard_normal((2000, 2))  # (s, p)
    reference = rng.standard_normal((500, 2)) + np.array([1.0, 0.0])  # (s', p)
    assert agreement.c2st(candidate, reference, rng, 'mlp') > 0.7


def test_one_generator_seed_gives_one_c2st() -> None:
    """The generator seeds the forest and the folds, so another seed gives another C2ST."""
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((60, 3)), rng.standard_normal((40, 3))
    first = agreement.c2st(candidate, reference, np.random.default_rng(3))
    again = agreement.c2st(candidate, reference, np.random.default_rng(3))
    other = agreement.c2st(candidate, reference, np.random.default_rng(4))
    assert first == again != other


# the arguments that name each classifier (the forest's none, since it is the default)
# and the tolerance of its AUC
STORED = [
    pytest.param({}, 'forest', 0.005, id='RF by default'),
    pytest.param({'classifier': 'mlp'}, 'mlp', 0.001, id='MLP'),
]


@pytest.mark.parametrize(('arguments', 'classifier', 'tolerance'), STORED)
def test_c2st_returns_the_forms_experiments_auc_on_the_stored_samples(
    arguments: dict[str, str], classifier: agreement.Classifier, tolerance: float
) -> None:
    """The forest and the tuned MLP scored these samples once on arm64 (fixtures/c2st.py),
    so C2ST trains the classifiers its verdicts rest on, ties included.
    A tree breaks an exact tie between two splits by rounding, which differs between CPUs:
    the forest scores 0.59885 on arm64 and 0.59831 on x86-64.
    Its tolerance lies above that gap and below the AUC's SD of 0.0085 over seeds.
    The MLP scores 0.63199 on both CPUs and sbibm's network 0.63509,
    so its tolerance lies below that gap.
    """
    stored = np.load(FIXTURES / 'c2st.npz')
    rng = np.random.default_rng(int(stored['seed']))
    auc = agreement.c2st(stored['candidate'], stored['reference'], rng, **arguments)
    assert auc == pytest.approx(stored[classifier], abs=tolerance)


def test_the_mlps_c2st_warns_about_nothing() -> None:
    """On 250 draws, the MLP stops at its cap of 200 epochs in every fold,
    which is the tuned setting and no failure to converge.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((150, 3))  # (s, p)
    reference = rng.standard_normal((100, 3))  # (s', p)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        agreement.c2st(candidate, reference, rng, 'mlp')


def _filled(sample: np.ndarray, value: float) -> np.ndarray:
    """The sample with each missing value set to `value`."""
    return np.where(np.isnan(sample), value, sample)


def test_c2st_ranks_a_missing_value_below_every_value() -> None:
    """A fifth of the first parameter is missing in both samples, which differ on it by 1 SD.
    Filling the gaps above every value instead scores differently,
    so the samples tell the two apart.
    """
    rng = np.random.default_rng(5)
    candidate = rng.standard_normal((60, 2))  # (s, p)
    reference = rng.standard_normal((40, 2)) + np.array([1.0, 0.0])  # (s', p)
    candidate[rng.random(60) < 0.2, 0] = np.nan
    reference[rng.random(40) < 0.2, 0] = np.nan
    missing = agreement.c2st(candidate, reference, np.random.default_rng(6))
    below = agreement.c2st(
        _filled(candidate, -10.0), _filled(reference, -10.0), np.random.default_rng(6)
    )
    above = agreement.c2st(
        _filled(candidate, 10.0), _filled(reference, 10.0), np.random.default_rng(6)
    )
    assert missing == below != above


# each example fits ten forests, so a few suffice
@settings(max_examples=10, deadline=None)
@given(samples=_samples(fewest_draws=5, missing=True), transform=MONOTONE)
def test_a_monotone_transform_leaves_c2st_unchanged(
    samples: tuple[np.ndarray, np.ndarray], transform: np.ufunc
) -> None:
    """The forest sees only the pooled ranks,
    which a monotone transform keeps, missing values included.
    """
    candidate, reference = samples
    before = agreement.c2st(candidate, reference, np.random.default_rng(7))
    after = agreement.c2st(transform(candidate), transform(reference), np.random.default_rng(7))
    assert before == after


def _surround(means: np.ndarray, offsets: list[float]) -> np.ndarray:
    """Draws at `offsets` around each posterior's mean, which they leave unchanged."""
    return means[:, None, :] + np.array(offsets)[None, :, None]  # (b, s, p)


def test_a_candidate_whose_means_equal_the_references_gives_a_correlation_of_1() -> None:
    means = np.random.default_rng(15).standard_normal((6, 2))  # (b, p)
    candidate = _surround(means, [-2.0, 2.0])
    reference = _surround(means, [-1.0, 0.0, 1.0])
    assert agreement.correlation(candidate, reference) == pytest.approx([1.0, 1.0])


def test_a_dataset_whose_reference_draws_are_all_nan_drops_out_of_the_correlation() -> None:
    """The candidate's draws in that dataset are finite, as a network's output, and not read."""
    rng = np.random.default_rng(16)
    candidate = rng.standard_normal((5, 20, 3))  # (b, s, p)
    reference = rng.standard_normal((5, 30, 3))  # (b, s', p)
    absent = reference.copy()
    absent[1, :, 2] = np.nan
    correlations = agreement.correlation(candidate, absent)
    held = [0, 2, 3, 4]
    expected = agreement.correlation(candidate[held], reference[held])
    np.testing.assert_allclose(correlations[2], expected[2])
    np.testing.assert_allclose(correlations[:2], agreement.correlation(candidate, reference)[:2])


def _spoil_datasets(where: str, value: float) -> tuple[np.ndarray, np.ndarray]:
    """A candidate's and a reference's draws of 5 datasets with one draw of `where` set to
    `value`, while the reference holds every parameter.
    """
    rng = np.random.default_rng(17)
    samples = {
        'candidate': rng.standard_normal((5, 20, 3)),
        'reference': rng.standard_normal((5, 30, 3)),
    }
    samples[where][0, 0, 0] = value
    return samples['candidate'], samples['reference']


@pytest.mark.parametrize(
    ('where', 'value'),
    [
        pytest.param('candidate', np.nan, id='a missing draw of the candidate'),
        pytest.param('reference', np.nan, id='one missing draw among the reference draws'),
        pytest.param('reference', -np.inf, id='an infinite draw of the reference'),
    ],
)
def test_the_correlation_refuses_a_non_finite_draw_of_a_present_parameter(
    where: str, value: float
) -> None:
    """A failed sampler's NaN or infinity yields no score."""
    with pytest.raises(ValueError, match='is not finite'):
        agreement.correlation(*_spoil_datasets(where, value))
