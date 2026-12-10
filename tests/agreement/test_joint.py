"""The joint module's seam: C2ST on a candidate's draws against a reference's draws."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from bayesvet.agreement import joint

FIXTURES = Path(__file__).parent.parent / 'fixtures'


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
    classifier: joint.Classifier,
) -> None:
    """Every classifier ranks each reference draw above each candidate draw, at unequal sizes.
    A parameter on which the samples overlap would lower C2ST, since a tree may split on it alone.
    """
    rng = np.random.default_rng(0)
    candidate = rng.random((60, 2))  # (s, p)
    reference = rng.random((40, 2)) + 2.0  # (s', p)
    assert joint.c2st(candidate, reference, rng, classifier) == 1.0


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_two_samples_of_one_distribution_score_a_c2st_near_half(
    classifier: joint.Classifier,
) -> None:
    """Chance stays at 0.5 at unequal sizes,
    since the AUC compares each reference draw with each candidate draw.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((150, 3))  # (s, p)
    reference = rng.standard_normal((100, 3))  # (s', p)
    assert joint.c2st(candidate, reference, rng, classifier) == pytest.approx(0.5, abs=0.1)


def test_the_mlp_detects_a_shift_at_unequal_sizes() -> None:
    """A shift of 1 SD allows an AUC of at most Φ(1/√2) ≈ 0.76, at four draws to one too."""
    rng = np.random.default_rng(8)
    candidate = rng.standard_normal((2000, 2))  # (s, p)
    reference = rng.standard_normal((500, 2)) + np.array([1.0, 0.0])  # (s', p)
    assert joint.c2st(candidate, reference, rng, 'mlp') > 0.7


def test_one_generator_seed_gives_one_c2st() -> None:
    """The generator seeds the forest and the folds, so another seed gives another C2ST."""
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((60, 3)), rng.standard_normal((40, 3))
    first = joint.c2st(candidate, reference, np.random.default_rng(3))
    again = joint.c2st(candidate, reference, np.random.default_rng(3))
    other = joint.c2st(candidate, reference, np.random.default_rng(4))
    assert first == again != other


# the arguments that name each classifier (the forest's none, since it is the default)
# and the tolerance of its AUC
STORED = [
    pytest.param({}, 'forest', 0.005, id='RF by default'),
    pytest.param({'classifier': 'mlp'}, 'mlp', 0.001, id='MLP'),
]


@pytest.mark.parametrize(('arguments', 'classifier', 'tolerance'), STORED)
def test_c2st_returns_the_forms_experiments_auc_on_the_stored_samples(
    arguments: dict[str, str], classifier: joint.Classifier, tolerance: float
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
    auc = joint.c2st(stored['candidate'], stored['reference'], rng, **arguments)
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
        joint.c2st(candidate, reference, rng, 'mlp')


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
    missing = joint.c2st(candidate, reference, np.random.default_rng(6))
    below = joint.c2st(
        _filled(candidate, -10.0), _filled(reference, -10.0), np.random.default_rng(6)
    )
    above = joint.c2st(_filled(candidate, 10.0), _filled(reference, 10.0), np.random.default_rng(6))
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
    before = joint.c2st(candidate, reference, np.random.default_rng(7))
    after = joint.c2st(transform(candidate), transform(reference), np.random.default_rng(7))
    assert before == after
