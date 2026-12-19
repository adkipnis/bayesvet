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
def _samples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference of 5 to 20 whole numbers on 1 to 3 parameters,
    so ties are common.
    """
    p = draw(st.integers(1, 3))
    values = st.integers(-10, 10).map(float)
    candidate = draw(arrays(np.float64, (draw(st.integers(5, 20)), p), elements=values))
    reference = draw(arrays(np.float64, (draw(st.integers(5, 20)), p), elements=values))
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
    candidate = rng.random((1, 60, 2))  # (b, s, p)
    reference = rng.random((1, 40, 2)) + 2.0  # (b, s', p)
    assert joint.c2st(candidate, reference, rng, classifier=classifier).tolist() == [1.0]


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_two_samples_of_one_distribution_score_a_c2st_near_half(
    classifier: joint.Classifier,
) -> None:
    """Chance stays at 0.5 at unequal sizes,
    since the AUC compares each reference draw with each candidate draw.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((1, 150, 3))  # (b, s, p)
    reference = rng.standard_normal((1, 100, 3))  # (b, s', p)
    auc = joint.c2st(candidate, reference, rng, classifier=classifier)
    assert auc == pytest.approx([0.5], abs=0.1)


def test_the_mlp_detects_a_shift_at_unequal_sizes() -> None:
    """A shift of 1 SD allows an AUC of at most Φ(1/√2) ≈ 0.76, at four draws to one too."""
    rng = np.random.default_rng(8)
    candidate = rng.standard_normal((1, 2000, 2))  # (b, s, p)
    reference = rng.standard_normal((1, 500, 2)) + np.array([1.0, 0.0])  # (b, s', p)
    assert joint.c2st(candidate, reference, rng, classifier='mlp')[0] > 0.7


def test_one_generator_seed_gives_one_c2st() -> None:
    """The generator seeds the forest and the folds, so another seed gives another C2ST."""
    rng = np.random.default_rng(2)
    candidate, reference = rng.standard_normal((1, 60, 3)), rng.standard_normal((1, 40, 3))
    first = joint.c2st(candidate, reference, np.random.default_rng(3))[0]
    again = joint.c2st(candidate, reference, np.random.default_rng(3))[0]
    other = joint.c2st(candidate, reference, np.random.default_rng(4))[0]
    assert first == again != other


EQUAL_WEIGHTS = [
    pytest.param(1.0, id='all ones'),
    pytest.param(0.1, id='all 0.1, whose mean differs from 0.1 by roundoff'),
]


@pytest.mark.parametrize('classifier', CLASSIFIERS)
@pytest.mark.parametrize('weight', EQUAL_WEIGHTS)
def test_equal_weights_reproduce_the_unweighted_c2st(
    weight: float, classifier: joint.Classifier
) -> None:
    """A caller need not branch on whether its method weights its draws.
    The forest draws another bootstrap once it gets weights, so equal weights must not reach it.
    The sizes differ, so the perceptron weighs each sample by the inverse of its size.
    """
    rng = np.random.default_rng(9)
    candidate = rng.standard_normal((1, 60, 2))  # (b, s, p)
    reference = rng.standard_normal((1, 40, 2)) + 0.5  # (b, s', p)
    weights = np.full((1, 60), weight)  # (b, s)
    weighted = joint.c2st(candidate, reference, np.random.default_rng(10), weights, classifier)
    unweighted = joint.c2st(candidate, reference, np.random.default_rng(10), classifier=classifier)
    assert weighted.tolist() == unweighted.tolist()


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_draws_of_weight_0_neither_train_the_classifier_nor_count_in_the_auc(
    classifier: joint.Classifier,
) -> None:
    """Candidate draws of weight 0 crowd the lower half of the reference three to one,
    and the other candidate draws share the upper half with the rest of the reference.
    Fit and scored on the weights, the classifier ranks each lower reference draw above each
    candidate draw and cannot tell the upper halves apart, an AUC of 1/2 · 1 + 1/2 · 1/2 = 3/4.
    Without the weights in the fit or in the AUC, both classifiers score below 0.4 here.
    """
    rng = np.random.default_rng(11)
    crowd = rng.random((1, 600, 1))  # (b, s, p)
    candidate = np.concatenate([crowd, rng.random((1, 200, 1)) + 2.0], axis=1)  # (b, s, p)
    reference = np.concatenate([rng.random((1, 200, 1)), rng.random((1, 200, 1)) + 2.0], axis=1)
    weights = np.repeat([[0.0, 1.0]], [600, 200], axis=1)  # (b, s)
    auc = joint.c2st(candidate, reference, rng, weights, classifier)
    assert auc == pytest.approx([0.75], abs=0.05)


# the forest's half fits ten forests on two datasets
@pytest.mark.slow
@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_two_datasets_score_as_they_do_in_sequence_on_one_generator(
    classifier: joint.Classifier,
) -> None:
    """Each dataset draws its classifier's seed and then its folds' from the caller's generator,
    so a batch scores as its datasets do one at a time, each on its own weights.
    """
    rng = np.random.default_rng(12)
    candidate = rng.standard_normal((2, 60, 2))  # (b, s, p)
    reference = rng.standard_normal((2, 40, 2)) + np.array([[[0.0]], [[0.5]]])  # (b, s', p)
    weights = rng.random((2, 60))  # (b, s)
    batch = joint.c2st(candidate, reference, np.random.default_rng(13), weights, classifier)
    in_turn = np.random.default_rng(13)
    first = joint.c2st(candidate[:1], reference[:1], in_turn, weights[:1], classifier)
    second = joint.c2st(candidate[1:], reference[1:], in_turn, weights[1:], classifier)
    assert batch.tolist() == first.tolist() + second.tolist()


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_a_padded_dataset_scores_as_the_dataset_without_its_absent_parameter(
    classifier: joint.Classifier,
) -> None:
    """A reference that is NaN in every draw marks its parameter absent,
    so the candidate's draws there, shifted by 3 SDs, carry no signal.
    The absent column is dropped, not tied, since it would move the forest's features per split
    and the perceptron's initial weights.
    """
    rng = np.random.default_rng(14)
    candidate = rng.standard_normal((1, 60, 3)) + np.array([0.0, 3.0, 0.0])  # (b, s, p)
    reference = rng.standard_normal((1, 40, 3))  # (b, s', p)
    reference[:, :, 1] = np.nan
    padded = joint.c2st(candidate, reference, np.random.default_rng(15), classifier=classifier)
    unpadded = joint.c2st(
        np.delete(candidate, 1, axis=2),
        np.delete(reference, 1, axis=2),
        np.random.default_rng(15),
        classifier=classifier,
    )
    assert padded.tolist() == unpadded.tolist()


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
    auc = joint.c2st(stored['candidate'][None], stored['reference'][None], rng, **arguments)
    assert auc == pytest.approx([float(stored[classifier])], abs=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize(
    'suffix', [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]
)
@pytest.mark.parametrize(('arguments', 'classifier', 'tolerance'), STORED)
def test_c2st_returns_its_stored_numbers_on_the_posteriors(
    arguments: dict[str, str], classifier: joint.Classifier, tolerance: float, suffix: str
) -> None:
    """Release 0.5.0 scored the first stored posteriors, one with an absent parameter, against
    their reference once (fixtures/stored.py), so a change of its numbers fails before a minor
    release. Each classifier keeps the tolerance of the stored samples, which covers the forest's
    tie-breaking on other CPUs.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    expected = stored[f'agreement_c2st_{classifier}{suffix}']
    datasets = len(expected)
    weights = stored['weights'][:datasets] if suffix else None
    rng = np.random.default_rng(int(stored['seed']))
    aucs = joint.c2st(
        stored['draws'][:datasets], stored['reference'][:datasets], rng, weights, **arguments
    )
    np.testing.assert_allclose(aucs, expected, rtol=0, atol=tolerance)


def test_the_mlps_c2st_warns_about_nothing() -> None:
    """On 250 draws, the MLP stops at its cap of 200 epochs in every fold,
    which is the tuned setting and no failure to converge.
    """
    rng = np.random.default_rng(1)
    candidate = rng.standard_normal((1, 150, 3))  # (b, s, p)
    reference = rng.standard_normal((1, 100, 3))  # (b, s', p)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        joint.c2st(candidate, reference, rng, classifier='mlp')


# a candidate and a reference of 10 draws of 2 parameters, which each refusal spoils one way
CANDIDATE, REFERENCE = np.random.default_rng(5).standard_normal((2, 1, 10, 2))  # (b, s, p) each


def _spoiled(sample: np.ndarray, value: float) -> np.ndarray:
    """The sample with one draw of its second parameter set to `value`."""
    spoiled = sample.copy()
    spoiled[0, 3, 1] = value
    return spoiled


REFUSALS = [
    pytest.param(_spoiled(CANDIDATE, np.nan), REFERENCE, None, 'not finite', id='a missing draw'),
    pytest.param(_spoiled(CANDIDATE, np.inf), REFERENCE, None, 'not finite', id='an infinite draw'),
    pytest.param(
        _spoiled(CANDIDATE, np.nan),
        REFERENCE,
        np.array([[1.0] * 3 + [0.0] + [1.0] * 6]),
        'not finite',
        id='a missing draw of weight 0, which still marks a failed sampler',
    ),
    pytest.param(
        CANDIDATE,
        _spoiled(REFERENCE, np.nan),
        None,
        'not finite',
        id='a reference missing only some draws, which leaves its parameter present',
    ),
    pytest.param(
        CANDIDATE, REFERENCE, np.array([[-1.0] + [1.0] * 9]), 'negative', id='a negative weight'
    ),
    pytest.param(
        CANDIDATE, REFERENCE[:, :, :1], None, 'parameters', id='a reference of one parameter'
    ),
    pytest.param(
        np.concatenate([CANDIDATE, CANDIDATE]),
        REFERENCE,
        None,
        'datasets',
        id='a candidate of two datasets',
    ),
]


@pytest.mark.parametrize(('candidate', 'reference', 'weights', 'message'), REFUSALS)
def test_c2st_refuses_samples_it_cannot_score(
    candidate: np.ndarray, reference: np.ndarray, weights: np.ndarray | None, message: str
) -> None:
    """A failed sampler's draw, invalid weights or a mismatched slice yields no AUC."""
    with pytest.raises(ValueError, match=message):
        joint.c2st(candidate, reference, np.random.default_rng(6), weights)


# each example fits ten forests, so a few suffice
@pytest.mark.slow
@settings(max_examples=10, deadline=None)
@given(samples=_samples(), transform=MONOTONE)
def test_a_monotone_transform_leaves_c2st_unchanged(
    samples: tuple[np.ndarray, np.ndarray], transform: np.ufunc
) -> None:
    """The forest sees only the pooled ranks, which a monotone transform keeps."""
    candidate, reference = samples
    before = joint.c2st(candidate[None], reference[None], np.random.default_rng(7))
    after = joint.c2st(
        transform(candidate)[None], transform(reference)[None], np.random.default_rng(7)
    )
    assert before.tolist() == after.tolist()
