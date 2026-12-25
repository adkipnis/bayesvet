"""The recovery module's seams: the bias, RMSE, NRMSE, correlation, z-score and contraction,
each on the draws of b posteriors against their ground truth.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from bayesvet.correctness import recovery

FIXTURES = Path(__file__).parent.parent / 'fixtures'


# =====================================================================================
# scores across datasets
# =====================================================================================


def _center_draws(ground_truth: np.ndarray, delta: float) -> np.ndarray:
    """Three draws per posterior, 1 apart around the ground truth plus `delta`,
    so each posterior mean lies `delta` from its ground truth.
    """
    spacing = np.array([-1.0, 0.0, 1.0])[None, :, None]  # (1, s, 1)
    return ground_truth[:, None, :] + delta + spacing  # (b, s, p)


@pytest.mark.parametrize(
    'delta',
    [
        pytest.param(0.0, id='posterior means equal to the ground truth'),
        pytest.param(0.7, id='a shift up'),
        pytest.param(-0.7, id='a shift down'),
    ],
)
def test_a_shift_by_delta_gives_bias_delta_rmse_its_size_and_correlation_1(delta: float) -> None:
    ground_truth = np.random.default_rng(12).standard_normal((6, 2))  # (b, p)
    draws = _center_draws(ground_truth, delta)
    assert recovery.bias(draws, ground_truth) == pytest.approx([delta, delta], abs=1e-12)
    assert recovery.rmse(draws, ground_truth) == pytest.approx([abs(delta)] * 2, abs=1e-12)
    assert recovery.correlation(draws, ground_truth) == pytest.approx([1.0, 1.0])


def test_the_nrmse_is_the_rmse_over_the_ground_truths_sd_with_ddof_1() -> None:
    """Ground truths 0 and 2 have the SD √2 with ddof=1 and 1 with ddof=0,
    and a shift by 1 gives the RMSE 1.
    """
    ground_truth = np.array([[0.0], [2.0]])  # (b, p)
    draws = _center_draws(ground_truth, 1.0)
    assert recovery.nrmse(draws, ground_truth) == pytest.approx([1 / np.sqrt(2)])


ACROSS_DATASETS = [
    pytest.param(recovery.rmse, id='RMSE'),
    pytest.param(recovery.nrmse, id='NRMSE'),
    pytest.param(recovery.bias, id='bias'),
    pytest.param(recovery.correlation, id='correlation'),
]


@pytest.mark.parametrize('metric', ACROSS_DATASETS)
def test_the_scores_across_datasets_count_only_the_datasets_that_hold_the_parameter(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
    posteriors: tuple[np.ndarray, np.ndarray],
    absent: tuple[np.ndarray, np.ndarray],
) -> None:
    draws, ground_truth = posteriors
    scores = metric(*absent)
    held = [0, 2, 3, 4]
    np.testing.assert_allclose(scores[2], metric(draws[held], ground_truth[held])[2])
    np.testing.assert_allclose(scores[:2], metric(draws, ground_truth)[:2])


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    ('metric', 'undefined'),
    [
        pytest.param(recovery.bias, [False, False, True], id='bias: a number from 1 dataset'),
        pytest.param(recovery.rmse, [False, False, True], id='RMSE: a number from 1 dataset'),
        pytest.param(recovery.nrmse, [False, True, True], id="NRMSE: the truth's SD needs 2"),
        pytest.param(recovery.correlation, [False, True, True], id='correlation: r needs 2'),
    ],
)
def test_a_parameter_in_too_few_datasets_for_a_score_gets_nan_without_a_warning(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray], undefined: list[bool]
) -> None:
    """A padded batch often holds a parameter in 1 dataset or none."""
    # the parameters are held by 2, 1 and 0 datasets
    ground_truth = np.array([[0.0, np.nan, np.nan], [2.0, 1.0, np.nan]])  # (b, p)
    draws = _center_draws(ground_truth, 0.5)
    scores = metric(draws, ground_truth)
    np.testing.assert_array_equal(np.isnan(scores), undefined)


# =====================================================================================
# scores per dataset
# =====================================================================================


@pytest.mark.parametrize(
    ('draws', 'ground_truth', 'prior_variances', 'z_scores', 'contractions'),
    [
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[3.0], [5.0], [7.0]]]),
            np.array([[1.0], [7.0]]),
            np.array([[16.0], [8.0]]),
            [[0.5], [-1.0]],
            [[3 / 4], [1 / 2]],
            id='means 2 and 5 with SD 2 against 1 and 7: (2 - 1)/2, (5 - 7)/2, 1 - 4/16, 1 - 4/8',
        ),
        pytest.param(
            np.array([[[0.0], [2.0], [4.0]], [[1.0], [3.0], [5.0]]]),
            np.array([[2.0], [3.0]]),
            np.array([[1.0], [2.0]]),
            [[0.0], [0.0]],
            [[-3.0], [-1.0]],
            id='SD 2 wider than the prior SDs 1 and √2: 1 - 4/1 and 1 - 4/2 are negative',
        ),
    ],
)
def test_the_z_score_and_contraction_of_two_datasets_match_their_values_worked_by_hand(
    draws: np.ndarray,
    ground_truth: np.ndarray,
    prior_variances: np.ndarray,
    z_scores: list,
    contractions: list,
) -> None:
    """Each dataset has a prior variance of its own, since priors may differ across datasets."""
    assert recovery.z_score(draws, ground_truth) == pytest.approx(np.array(z_scores))
    contracted = recovery.contraction(draws, ground_truth, prior_variances)
    assert contracted == pytest.approx(np.array(contractions))


def _contract(
    draws: np.ndarray, ground_truth: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """The contraction under prior variances of 2,
    NaN where a parameter is absent, as a padded array holds them.
    """
    prior_variances = np.where(np.isnan(ground_truth), np.nan, 2.0)  # (b, p)
    return recovery.contraction(draws, ground_truth, prior_variances, weights)


PER_DATASET = [
    pytest.param(recovery.z_score, id='z-score'),
    pytest.param(_contract, id='contraction'),
]


@pytest.mark.parametrize('metric', PER_DATASET)
def test_an_absent_parameter_scores_nan_and_the_other_datasets_score_as_without_it(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray],
    posteriors: tuple[np.ndarray, np.ndarray],
    absent: tuple[np.ndarray, np.ndarray],
) -> None:
    draws, ground_truth = posteriors
    scores = metric(*absent)
    held = [0, 2, 3, 4]
    assert np.isnan(scores[1, 2])
    np.testing.assert_allclose(scores[held, 2], metric(draws[held], ground_truth[held])[:, 2])
    np.testing.assert_allclose(scores[:, :2], metric(draws, ground_truth)[:, :2])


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
    value: float, absent: tuple[np.ndarray, np.ndarray]
) -> None:
    """A padded batch may hold any prior variance for an absent parameter, which the contraction
    neither refuses nor divides into a number.
    """
    draws, ground_truth = absent
    prior_variances = np.ones((5, 3))  # (b, p)
    prior_variances[1, 2] = value
    contractions = recovery.contraction(draws, ground_truth, prior_variances)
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
    value: float, posteriors: tuple[np.ndarray, np.ndarray]
) -> None:
    draws, ground_truth = posteriors
    prior_variances = np.ones((5, 3))  # (b, p)
    prior_variances[0, 0] = value
    with pytest.raises(ValueError, match='prior variance'):
        recovery.contraction(draws, ground_truth, prior_variances)


# =====================================================================================
# every score
# =====================================================================================


SCORES = [*ACROSS_DATASETS, *PER_DATASET]


@pytest.mark.parametrize('metric', SCORES)
def test_weights_of_0_drop_their_draws_from_every_score(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    posteriors: tuple[np.ndarray, np.ndarray],
) -> None:
    """Equal weights would give the unweighted SD too, so only dropped draws show that a score
    passes its weights on.
    """
    draws, ground_truth = posteriors
    weights = np.ones((5, 20))  # (b, s)
    weights[:, 10:] = 0.0
    kept = metric(draws[:, :10], ground_truth, None)
    np.testing.assert_allclose(metric(draws, ground_truth, weights), kept)


@pytest.mark.parametrize('metric', SCORES)
def test_invalid_inputs_raise(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    spoiled: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str],
) -> None:
    inputs, message = spoiled
    with pytest.raises(ValueError, match=message):
        metric(*inputs)


# =====================================================================================
# stored numbers
# =====================================================================================


WEIGHTINGS = [pytest.param('', id='unweighted'), pytest.param('_weighted', id='weighted')]


@pytest.mark.parametrize('suffix', WEIGHTINGS)
@pytest.mark.parametrize('metric', [*ACROSS_DATASETS, pytest.param(recovery.z_score, id='z-score')])
def test_the_scores_return_their_stored_numbers(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], suffix: str
) -> None:
    """Release 0.2.0 scored the stored posteriors once (fixtures/stored.py), so a change of its
    numbers fails before a minor release. Sums differ between CPUs only in their last digits.
    """
    stored = np.load(FIXTURES / 'stored.npz')
    weights = stored['weights'] if suffix else None
    scores = metric(stored['draws'], stored['ground_truth'], weights)
    expected = stored[f'correctness_{metric.__name__}{suffix}']
    np.testing.assert_allclose(scores, expected, rtol=1e-12)


@pytest.mark.parametrize('suffix', WEIGHTINGS)
def test_the_contraction_returns_its_stored_numbers(suffix: str) -> None:
    """The contraction reads the stored prior variances besides the posteriors."""
    stored = np.load(FIXTURES / 'stored.npz')
    weights = stored['weights'] if suffix else None
    inputs = stored['draws'], stored['ground_truth'], stored['prior_variances']
    scores = recovery.contraction(*inputs, weights)
    expected = stored[f'correctness_contraction{suffix}']
    np.testing.assert_allclose(scores, expected, rtol=1e-12)
