"""The agreement module's seams: the mean difference, the sigma ratio, W1, the PIT distance
and C2ST, each on a candidate's draws against a reference's draws.
"""

from __future__ import annotations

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


# worked by hand: a reference draw's PIT is the share of the candidate's draws below it,
# a tie counting half, and the distance is twice the area between the PITs'
# distribution function and the diagonal
WORKED_PIT_DISTANCES = [
    pytest.param(
        [1.0, 2.0, 3.0, 4.0], [2.0, 5.0], 13 / 32, id='a tie: PITs 3/8 and 1, area 9/128 + 17/128'
    ),
    pytest.param(
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        1 / 8,
        id='equal samples: PITs 1/8, 3/8, 5/8, 7/8, area 1/16, so 1/(2s) and not 0',
    ),
    pytest.param([0.0, 1.0], [2.0, 3.0], 1.0, id='disjoint, the reference above: PITs 1, area 1/2'),
    pytest.param([2.0, 3.0], [0.0, 1.0], 1.0, id='disjoint, the reference below: PITs 0, area 1/2'),
]


@pytest.mark.parametrize(('candidate', 'reference', 'expected'), WORKED_PIT_DISTANCES)
def test_the_pit_distance_is_twice_the_area_between_the_pits_distribution_and_the_diagonal(
    candidate: list[float], reference: list[float], expected: float
) -> None:
    distance = agreement.pitDistance(np.array(candidate)[:, None], np.array(reference)[:, None])
    assert distance == pytest.approx([expected])


PER_PARAMETER = [
    pytest.param(agreement.mean_difference, id='mean difference'),
    pytest.param(agreement.sigma_ratio, id='sigma ratio'),
    pytest.param(agreement.wasserstein, id='W1'),
    pytest.param(agreement.pitDistance, id='PIT distance'),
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


@given(samples=_samples(), transform=MONOTONE)
def test_a_monotone_transform_leaves_the_pit_distance_unchanged(
    samples: tuple[np.ndarray, np.ndarray], transform: np.ufunc
) -> None:
    """The PITs depend only on the order of the draws, ties included."""
    candidate, reference = samples
    before = agreement.pitDistance(candidate, reference)
    after = agreement.pitDistance(transform(candidate), transform(reference))
    assert np.array_equal(before, after)


@st.composite
def _distinctSamples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of one parameter, 2 to 40 draws between them, no two equal."""
    pooled = draw(st.lists(st.integers(-100, 100), min_size=2, max_size=40, unique=True))
    s = draw(st.integers(1, len(pooled) - 1))
    draws = np.array(pooled, dtype=float)[:, None]  # (s + s', 1)
    return draws[:s], draws[s:]


@given(samples=_distinctSamples())
def test_the_pit_distance_is_symmetric_in_samples_without_ties(
    samples: tuple[np.ndarray, np.ndarray],
) -> None:
    """Ranking either sample among the other traces one path through the pooled order,
    so without ties both directions enclose the same area with the diagonal.
    """
    candidate, reference = samples
    forward = agreement.pitDistance(candidate, reference)
    backward = agreement.pitDistance(reference, candidate)
    assert forward == pytest.approx(backward, abs=1e-12)


def test_samples_disjoint_on_every_parameter_score_a_c2st_of_1() -> None:
    """Every split a tree tries can tell the samples apart, at unequal sizes.
    A parameter on which they overlap would lower C2ST, since a tree may split on it alone.
    """
    rng = np.random.default_rng(0)
    candidate = rng.random((60, 2))  # (s, p)
    reference = rng.random((40, 2)) + 2.0  # (s', p)
    assert agreement.c2st(candidate, reference, rng) == 1.0


def test_two_samples_of_one_distribution_score_a_c2st_near_half() -> None:
    """Chance stays at 0.5 at unequal sizes, since the accuracy is balanced."""
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((150, 3))  # (s, p)
    reference = rng.standard_normal((100, 3))  # (s', p)
    assert agreement.c2st(candidate, reference, rng) == pytest.approx(0.5, abs=0.1)


def test_one_generator_seed_gives_one_c2st() -> None:
    """The generator seeds the forest and the folds, so another seed gives another C2ST."""
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((60, 3)), rng.standard_normal((40, 3))
    first = agreement.c2st(candidate, reference, np.random.default_rng(3))
    again = agreement.c2st(candidate, reference, np.random.default_rng(3))
    other = agreement.c2st(candidate, reference, np.random.default_rng(4))
    assert first == again != other


def test_c2st_returns_tabdgps_statistic_on_the_stored_samples() -> None:
    """TabDGP's fidelity.c2st scored these samples once (fixtures/c2st.py),
    so moving C2ST here changes no number, ties and missing values included.
    """
    stored = np.load(FIXTURES / 'c2st.npz')
    rng = np.random.default_rng(int(stored['seed']))
    assert agreement.c2st(stored['draws'], stored['reference'], rng) == stored['statistic']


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
