"""The forms experiment's seams: the perturbations, the challengers, the scoring of a problem,
the detection rule and the margins its three rules read. Run by hand from the repo root:

    uv run --group experiments pytest experiments/forms
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import RandomForestClassifier

from bayesvet import agreement

sys.path.insert(0, str(Path(__file__).parent))  # forms.py is a script, not a package module

import forms


def _halves(rng: np.random.Generator, s: int = 2_000) -> tuple[np.ndarray, np.ndarray]:
    """A candidate and a reference half of two correlated parameters, one of them skewed."""
    normal = rng.standard_normal((2 * s, 2))  # (2s, 2)
    draws = np.column_stack([np.exp(normal[:, 0]), normal[:, 0] + normal[:, 1]])  # (2s, 2)
    return draws[:s], draws[s:]


# =====================================================================================
# the perturbations
# =====================================================================================


def test_a_shift_moves_the_mean_difference_by_its_size() -> None:
    """The shift is measured in the reference's SDs, the unit of the mean difference."""
    candidate, reference = _halves(np.random.default_rng(0))
    shifted = forms.perturb(candidate, reference, 'shift', 0.2, np.random.default_rng(1))
    moved = agreement.meanDifference(shifted, reference) - agreement.meanDifference(
        candidate, reference
    )
    assert moved == pytest.approx([0.2, 0.2])


@pytest.mark.parametrize(
    ('perturbation', 'factor'),
    [pytest.param('inflate', 1.5, id='inflate'), pytest.param('deflate', 1 / 1.5, id='deflate')],
)
def test_a_scale_multiplies_the_sigma_ratio_and_keeps_the_mean(
    perturbation: forms.Perturbation, factor: float
) -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    scaled = forms.perturb(candidate, reference, perturbation, 1.5, np.random.default_rng(1))
    ratio = agreement.sigmaRatio(scaled, reference) / agreement.sigmaRatio(candidate, reference)
    assert ratio == pytest.approx([factor, factor])
    assert scaled.mean(axis=0) == pytest.approx(candidate.mean(axis=0))


def _unchangedRows(before: np.ndarray, after: np.ndarray) -> int:
    return int(np.all(before == after, axis=1).sum())


def test_the_gaussian_replaces_only_its_share_of_the_rows() -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    replaced = forms.perturb(candidate, reference, 'gaussian', 0.25, np.random.default_rng(1))
    assert _unchangedRows(candidate, replaced) == 1_500


def test_the_gaussian_makes_a_skewed_marginal_symmetric_with_its_mean_and_sd() -> None:
    """The first parameter is log-normal, with a skewness near 6."""
    candidate, reference = _halves(np.random.default_rng(0))
    replaced = forms.perturb(candidate, reference, 'gaussian', 1.0, np.random.default_rng(1))
    assert abs(stats.skew(replaced[:, 0])) < 0.3
    assert agreement.meanDifference(replaced, candidate) == pytest.approx([0, 0], abs=0.1)
    assert agreement.sigmaRatio(replaced, candidate) == pytest.approx([1, 1], abs=0.1)


def test_the_permuted_columns_keep_every_marginal() -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    permuted = forms.perturb(candidate, reference, 'permute', 0.5, np.random.default_rng(1))
    assert np.array_equal(np.sort(permuted, axis=0), np.sort(candidate, axis=0))


def test_the_permuted_columns_break_the_correlation() -> None:
    """The two parameters share a Gaussian term, with a rank correlation near 0.7."""
    candidate, reference = _halves(np.random.default_rng(0))
    permuted = forms.perturb(candidate, reference, 'permute', 1.0, np.random.default_rng(1))
    assert abs(stats.spearmanr(permuted[:, 0], permuted[:, 1]).statistic) < 0.1


# the draws 0 to 9 have the quartiles 2.25 and 6.75 and the median 4.5 by linear interpolation,
# so 3 to 6 are the bulk, and half the way to their targets leaves 0 to 2 and 7 to 9 in place
BULK_CHANGES = [
    pytest.param(
        'flatten',
        [0, 1, 2, 2.625, 3.125, 5.875, 6.375, 7, 8, 9],
        id='flatten: toward the quartile on their side of the median',
    ),
    pytest.param(
        'sharpen', [0, 1, 2, 3.75, 4.25, 4.75, 5.25, 7, 8, 9], id='sharpen: toward the median'
    ),
]


@pytest.mark.parametrize(('perturbation', 'expected'), BULK_CHANGES)
def test_a_bulk_change_moves_only_the_draws_between_the_quartiles(
    perturbation: forms.Perturbation, expected: list[float]
) -> None:
    candidate = np.arange(10.0)[:, None]  # (10, 1)
    changed = forms.perturb(candidate, candidate, perturbation, 0.5, np.random.default_rng(0))
    assert changed[:, 0] == pytest.approx(expected)


# =====================================================================================
# the challengers
# =====================================================================================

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
    distance = forms.pitDistance(np.array(candidate)[:, None], np.array(reference)[:, None])
    assert distance == pytest.approx([expected])


# the candidate's draws 1 to 4 put the reference's 1.5, 2.5 and 3.5 at the PITs 1/4, 1/2 and 3/4,
# whose 10, 25, 50, 75 and 90% quantiles by linear interpolation are 0.3, 0.375, 0.5, 0.625
# and 0.7, off by 0.2, 0.125, 0, 0.125 and 0.2, which average 0.13
QUANTILE_DISTANCES = [
    pytest.param([1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5], 0.13, id='worked by hand'),
    pytest.param([1.0, 2.0], [3.0, 4.0], 0.5, id='disjoint, the reference above'),
    pytest.param([3.0, 4.0], [1.0, 2.0], 0.5, id='disjoint, the reference below'),
]


@pytest.mark.parametrize(('candidate', 'reference', 'distance'), QUANTILE_DISTANCES)
def test_the_quantile_distance_averages_the_five_quantiles_gaps_to_uniform(
    candidate: list[float], reference: list[float], distance: float
) -> None:
    columns = forms.quantileDistance(np.array([candidate]).T, np.array([reference]).T)
    assert columns == pytest.approx([distance])


def test_the_classifier_test_with_the_forest_returns_c2st() -> None:
    """Pins that the network's C2ST differs from agreement's in its classifier alone."""
    candidate, reference = _halves(np.random.default_rng(0), s=200)
    forest = RandomForestClassifier()
    accuracy = forms.classifierTest(forest, candidate, reference, np.random.default_rng(1))
    assert accuracy == agreement.c2st(candidate, reference, np.random.default_rng(1))


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def test_four_equal_chains_score_w1_0_at_the_null_and_its_size_under_a_shift() -> None:
    """W1 of a sample against its own copy moved by δ reference SDs is exactly δ,
    so the scores pin that the shift falls on the candidate half and is averaged over the splits.
    """
    draws = np.random.default_rng(0).standard_normal((50, 2))  # (s, p)
    chains = np.stack([draws] * 4)  # (4, s, p)
    table = forms.scoreProblem(chains, ['a', 'b'], forms.GRID, np.random.default_rng(1))
    shifted = table[(table['metric'] == 'w1') & (table['perturbation'] == 'shift')]
    assert shifted[['null_0', 'null_1', 'null_2']].to_numpy() == pytest.approx(0)
    assert shifted['score'].to_numpy() == pytest.approx(shifted['size'].to_numpy())


# =====================================================================================
# the detection rule and the margins
# =====================================================================================

# problem a's first parameter rises above its largest null and its second only reaches it,
# problem b's one parameter rises above it, so W1 detects the shift on half of a and all of b;
# C2ST rises above its largest null on a but not on b
HAND_SCORES = [
    ('a', 'w1', 'x', 'shift', 0.1, 0.5, 0.1, 0.2, 0.3),
    ('a', 'w1', 'y', 'shift', 0.1, 0.3, 0.1, 0.3, 0.2),
    ('b', 'w1', 'z', 'shift', 0.1, 0.4, 0.1, 0.1, 0.1),
    ('a', 'forest', None, 'permute', 1.0, 0.6, 0.5, 0.52, 0.55),
    ('b', 'forest', None, 'permute', 1.0, 0.54, 0.5, 0.55, 0.51),
]
HAND_COLUMNS = ['problem', 'metric', 'parameter', 'perturbation', 'size', 'score']
HAND_COLUMNS += ['null_0', 'null_1', 'null_2']


def _ratesByCell(rates: pd.DataFrame) -> dict[tuple[str, str, float], float]:
    cells = zip(rates['metric'], rates['perturbation'], rates['size'], rates['rate'])
    return {(metric, perturbation, size): rate for metric, perturbation, size, rate in cells}


def test_a_problem_counts_by_its_share_of_parameters_above_their_largest_null() -> None:
    table = pd.DataFrame(HAND_SCORES, columns=HAND_COLUMNS)
    rates = forms.detectionRates(table)
    assert _ratesByCell(rates) == {('forest', 'permute', 1.0): 50.0, ('w1', 'shift', 0.1): 75.0}


# the challenger leads by 15 points at the smallest shift and trails by 20 at the largest,
# while W1's rates take no part
HAND_RATES = [
    ('pit', 'shift', 0.05, 10.0),
    ('pit', 'shift', 0.1, 40.0),
    ('pit', 'shift', 0.2, 90.0),
    ('quantiles', 'shift', 0.05, 25.0),
    ('quantiles', 'shift', 0.1, 38.0),
    ('quantiles', 'shift', 0.2, 70.0),
    ('w1', 'shift', 0.05, 100.0),
]


def test_the_margins_are_the_challengers_largest_lead_and_largest_trail() -> None:
    rates = pd.DataFrame(HAND_RATES, columns=['metric', 'perturbation', 'size', 'rate'])
    assert forms.margins(rates, 'pit', 'quantiles') == pytest.approx((15.0, 20.0))


# W1's floors 1, 1.2, 2, 0.5 and 1 have the median 1, and 2 and 0.5 lie beyond a factor of 1.5,
# while the PIT distance's floors are all equal; parameter x is scored under two perturbations
# and counts once
HAND_FLOORS = [
    ('a', 'w1', 'x', 'shift', 0.1, 0.9, 1.1),
    ('a', 'w1', 'x', 'inflate', 1.1, 0.9, 1.1),
    ('a', 'w1', 'y', 'shift', 0.1, 1.2, 1.2),
    ('b', 'w1', 'x', 'shift', 0.1, 2.0, 2.0),
    ('b', 'w1', 'y', 'shift', 0.1, 0.5, 0.5),
    ('c', 'w1', 'x', 'shift', 0.1, 1.0, 1.0),
    ('a', 'pit', 'x', 'shift', 0.1, 0.03, 0.03),
    ('b', 'pit', 'x', 'shift', 0.1, 0.03, 0.03),
]


def test_the_floor_share_counts_parameters_within_a_factor_of_1_5_of_the_median_floor() -> None:
    table = pd.DataFrame(
        HAND_FLOORS,
        columns=['problem', 'metric', 'parameter', 'perturbation', 'size', 'null_0', 'null_1'],
    )
    table['null_2'] = table['null_1']
    shares = forms.floorShares(table)
    assert shares.to_dict() == pytest.approx({'pit': 100.0, 'w1': 60.0})
