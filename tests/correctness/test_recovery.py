"""The recovery module's seams: the RMSE, NRMSE, bias, correlation, z-score and contraction,
each on the draws of b posteriors against their ground truth.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from bayesvet.correctness import recovery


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


def _draw_posteriors(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draws of 5 posteriors of 3 parameters and their ground truth,
    rounded to one decimal so ties are common.
    """
    draws = rng.standard_normal((5, 20, 3)).round(1)  # (b, s, p)
    ground_truth = rng.standard_normal((5, 3)).round(1)  # (b, p)
    return draws, ground_truth


def _remove_parameter(
    draws: np.ndarray, ground_truth: np.ndarray, dataset: int, parameter: int, pad: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the draws and the ground truth with one parameter absent from one dataset,
    its draws NaN as a padded array would hold them, or else left as a network's output.
    """
    draws = draws.copy()
    ground_truth = ground_truth.copy()
    if pad:
        draws[dataset, :, parameter] = np.nan
    ground_truth[dataset, parameter] = np.nan
    return draws, ground_truth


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

PADS = [
    pytest.param(True, id='draws padded with NaN'),
    pytest.param(False, id="draws left as a network's output"),
]


@pytest.mark.parametrize('metric', PER_DATASET)
@pytest.mark.parametrize('pad', PADS)
def test_an_absent_parameter_scores_nan_and_the_other_datasets_score_as_without_it(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray], pad: bool
) -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(13))
    scores = metric(*_remove_parameter(draws, ground_truth, 1, 2, pad))
    held = [0, 2, 3, 4]
    assert np.isnan(scores[1, 2])
    np.testing.assert_allclose(scores[held, 2], metric(draws[held], ground_truth[held])[:, 2])
    np.testing.assert_allclose(scores[:, :2], metric(draws, ground_truth)[:, :2])


ACROSS_DATASETS = [
    pytest.param(recovery.rmse, id='RMSE'),
    pytest.param(recovery.nrmse, id='NRMSE'),
    pytest.param(recovery.bias, id='bias'),
    pytest.param(recovery.correlation, id='correlation'),
]


@pytest.mark.parametrize('metric', ACROSS_DATASETS)
@pytest.mark.parametrize('pad', PADS)
def test_the_statistics_across_datasets_count_only_the_datasets_that_hold_the_parameter(
    metric: Callable[[np.ndarray, np.ndarray], np.ndarray], pad: bool
) -> None:
    draws, ground_truth = _draw_posteriors(np.random.default_rng(14))
    statistics = metric(*_remove_parameter(draws, ground_truth, 1, 2, pad))
    held = [0, 2, 3, 4]
    np.testing.assert_allclose(statistics[2], metric(draws[held], ground_truth[held])[2])
    np.testing.assert_allclose(statistics[:2], metric(draws, ground_truth)[:2])


def _spoil(where: str, value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draws, ground truth and weights with one entry of `where` set to `value`."""
    draws, ground_truth = _draw_posteriors(np.random.default_rng(3))
    weights = np.ones((5, 20))  # (b, s)
    spoiled = {'draws': draws, 'ground_truth': ground_truth, 'weights': weights}
    spoiled[where].flat[0] = value
    return draws, ground_truth, weights


@pytest.mark.parametrize(
    ('where', 'value'),
    [
        pytest.param('draws', np.nan, id='a NaN draw of a present parameter: a failed sampler'),
        pytest.param('draws', np.inf, id='an infinite draw'),
        pytest.param('ground_truth', -np.inf, id='an infinite ground truth'),
        pytest.param('weights', np.nan, id='a NaN weight'),
        pytest.param('weights', np.inf, id='an infinite weight'),
        pytest.param('weights', -0.1, id='a negative weight'),
    ],
)
@pytest.mark.parametrize('metric', [*ACROSS_DATASETS, *PER_DATASET])
def test_invalid_inputs_raise(
    metric: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], where: str, value: float
) -> None:
    with pytest.raises(ValueError):
        metric(*_spoil(where, value))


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
    draws, ground_truth = _draw_posteriors(np.random.default_rng(15))
    prior_variances = np.ones((5, 3))  # (b, p)
    prior_variances[0, 0] = value
    with pytest.raises(ValueError, match='prior variance'):
        recovery.contraction(draws, ground_truth, prior_variances)
