"""The forms experiment's seams: the axes, the challengers, the scoring of a problem,
the suite's table, the verdict and the continuity with version 1. Run by hand from the repo root:

    uv run --group experiments pytest experiments/forms
"""

from __future__ import annotations

import sys
import typing
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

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


@pytest.mark.parametrize('axis', typing.get_args(forms.Axis))
def test_an_axis_has_six_sizes_each_double_the_last(axis: forms.Axis) -> None:
    """For a factor of the SD, its excess over 1 doubles."""
    sizes = np.array(forms.SIZES[axis])  # (6,)
    if axis in ('inflate', 'deflate'):
        sizes = sizes - 1
    assert sizes[1:] / sizes[:-1] == pytest.approx([2] * 5)


def test_a_shift_moves_the_mean_difference_by_its_size() -> None:
    """The shift is measured in the reference's SDs, the unit of the mean difference."""
    candidate, reference = _halves(np.random.default_rng(0))
    shifted = forms.perturb(candidate, reference, 'shift', 0.2, np.random.default_rng(1))
    moved = agreement.mean_difference(shifted, reference) - agreement.mean_difference(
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
    ratio = agreement.sigma_ratio(scaled, reference) / agreement.sigma_ratio(candidate, reference)
    assert ratio == pytest.approx([factor, factor])
    assert scaled.mean(axis=0) == pytest.approx(candidate.mean(axis=0))


@pytest.mark.parametrize('axis', ['permute', 'shrink', 'copula'])
def test_a_joint_axis_keeps_each_columns_draws(axis: forms.Axis) -> None:
    """A reordering of each column's own draws keeps every marginal exact."""
    candidate, reference = _halves(np.random.default_rng(0))
    changed = forms.perturb(
        candidate, reference, axis, forms.SIZES[axis][3], np.random.default_rng(1)
    )
    assert np.array_equal(np.sort(changed, axis=0), np.sort(candidate, axis=0))


def test_the_permuted_columns_break_the_correlation() -> None:
    """The two parameters share a Gaussian term, with a rank correlation near 0.7."""
    candidate, reference = _halves(np.random.default_rng(0))
    permuted = forms.perturb(candidate, reference, 'permute', 1.0, np.random.default_rng(1))
    assert abs(stats.spearmanr(permuted[:, 0], permuted[:, 1]).statistic) < 0.1


def _correlateNormalScores(draws: np.ndarray) -> float:
    """The correlation of two columns' normal scores, the linear correlation of their copula."""
    scores = stats.norm.ppf((stats.rankdata(draws, axis=0) - 0.5) / len(draws))  # (s, 2)
    return float(np.corrcoef(scores, rowvar=False)[0, 1])


def test_shrinking_by_half_halves_the_normal_score_correlation() -> None:
    """The first parameter's normal scores are the shared Gaussian term's, so the correlation is 0.71."""
    candidate, reference = _halves(np.random.default_rng(0))
    shrunk = forms.perturb(candidate, reference, 'shrink', 0.5, np.random.default_rng(1))
    halved = _correlateNormalScores(candidate) / 2
    assert _correlateNormalScores(shrunk) == pytest.approx(halved, abs=0.05)


def test_the_copula_swap_keeps_the_normal_score_correlation() -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    swapped = forms.perturb(candidate, reference, 'copula', 1.0, np.random.default_rng(1))
    kept = _correlateNormalScores(candidate)
    assert _correlateNormalScores(swapped) == pytest.approx(kept, abs=0.05)


def test_the_copula_swap_breaks_a_curved_dependence() -> None:
    """The second parameter is the first one squared, so their normal scores are uncorrelated
    while the second follows the first's absolute value.
    """
    x = np.random.default_rng(0).standard_normal(2_000)
    candidate = np.column_stack([x, x**2])  # (s, 2)
    swapped = forms.perturb(candidate, candidate, 'copula', 1.0, np.random.default_rng(1))
    following = stats.spearmanr(np.abs(swapped[:, 0]), swapped[:, 1]).statistic
    assert abs(following) < 0.1


MARGINAL_AXES = ['shift', 'inflate', 'deflate', 'flatten', 'sharpen', 'heavier', 'lighter', 'skew']


@pytest.mark.parametrize('axis', MARGINAL_AXES)
def test_a_marginal_axis_keeps_each_columns_order(axis: forms.Axis) -> None:
    """An increasing map of each column keeps the dependence between the columns."""
    candidate, reference = _halves(np.random.default_rng(0))
    changed = forms.perturb(
        candidate, reference, axis, forms.SIZES[axis][-1], np.random.default_rng(1)
    )
    assert np.array_equal(np.argsort(changed, axis=0), np.argsort(candidate, axis=0))


@pytest.mark.parametrize('axis', ['flatten', 'sharpen', 'heavier', 'lighter', 'skew'])
def test_a_shape_axis_keeps_each_columns_mean_and_sd(axis: forms.Axis) -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    changed = forms.perturb(
        candidate, reference, axis, forms.SIZES[axis][-1], np.random.default_rng(1)
    )
    assert changed.mean(axis=0) == pytest.approx(candidate.mean(axis=0))
    assert changed.std(axis=0, ddof=1) == pytest.approx(candidate.std(axis=0, ddof=1))


BULK_CELLS = [
    pytest.param(axis, size, id=f'{axis} {size}')
    for axis in ('flatten', 'sharpen')
    for size in forms.SIZES[axis]
]


@pytest.mark.parametrize(('axis', 'size'), BULK_CELLS)
def test_a_bulk_axis_leaves_no_gap_between_neighboring_draws(axis: forms.Axis, size: float) -> None:
    """A map that jumps leaves a stretch of the bulk without candidate draws,
    which a classifier reads as easily as a change of shape.
    On a standard normal's 2,000 quantiles, the widest gap between neighbors in the central 60%,
    which spans both quartiles, lies at its edge, and a smooth map at most doubles it.
    """
    s = 2_000
    candidate = stats.norm.ppf((np.arange(s) + 0.5) / s)[:, None]  # (s, 1)
    changed = forms.perturb(candidate, candidate, axis, size, np.random.default_rng(0))
    central = slice(s // 5, 4 * s // 5)
    widest = np.diff(candidate[central, 0]).max()
    assert np.diff(changed[central, 0]).max() < 2 * widest


def test_a_stuck_chain_freezes_a_stretch_of_its_share_inside_chain_0_at_its_first_draw() -> None:
    """A candidate half holds chain 0 in its first half, and 4% of its 2,000 draws are 80,
    the first of which stays while the 79 after it repeat it.
    """
    candidate, reference = _halves(np.random.default_rng(0))
    stuck = forms.perturb(candidate, reference, 'stuck', 0.04, np.random.default_rng(1))
    changed = np.flatnonzero(np.any(stuck != candidate, axis=1))  # (79,)
    first, last = changed[0] - 1, changed[-1]
    assert np.array_equal(changed, np.arange(first + 1, first + 80))
    assert last < 1_000
    assert np.all(stuck[first : last + 1] == candidate[first])


# a shape axis changes one moment of each column, on the normal and on the log-normal one
SHAPE_MOMENTS = [
    pytest.param('heavier', stats.kurtosis, 1, id='heavier tails raise the kurtosis'),
    pytest.param('lighter', stats.kurtosis, -1, id='lighter tails lower the kurtosis'),
    pytest.param('sharpen', stats.kurtosis, 1, id='a sharper bulk raises the kurtosis'),
    pytest.param('flatten', stats.kurtosis, -1, id='a flatter bulk lowers the kurtosis'),
    pytest.param('skew', stats.skew, 1, id='skew raises the skewness'),
]


@pytest.mark.parametrize(('axis', 'moment', 'direction'), SHAPE_MOMENTS)
def test_a_shape_axis_moves_its_moment_in_its_direction(
    axis: forms.Axis, moment: Callable[..., np.ndarray], direction: int
) -> None:
    candidate, reference = _halves(np.random.default_rng(0))
    size = forms.SIZES[axis][3]
    changed = forms.perturb(candidate, reference, axis, size, np.random.default_rng(1))
    moved = moment(changed, axis=0) - moment(candidate, axis=0)  # (2,)
    assert np.all(np.sign(moved) == direction)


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


# sbibm's network has ten units per parameter in each layer,
# BayesFlow's the smallest power of two above that
NETWORK_WIDTHS = [
    pytest.param('sbibm', 2, 20, id='sbibm, p 2'),
    pytest.param('sbibm', 198, 1_980, id='sbibm, p 198'),
    pytest.param('bayesflow', 2, 32, id='bayesflow, p 2: 20 rounds up to 32'),
    pytest.param('bayesflow', 13, 256, id='bayesflow, p 13: 130 rounds up to 256'),
    pytest.param('bayesflow', 198, 2_048, id='bayesflow, p 198: 1,980 rounds up to 2,048'),
]


@pytest.mark.parametrize(('classifier', 'p', 'width'), NETWORK_WIDTHS)
def test_a_network_has_two_layers_of_its_width(
    classifier: forms.Classifier, p: int, width: int
) -> None:
    network = forms.buildClassifier(classifier, p)
    assert network.hidden_layer_sizes == (width, width)


def test_the_classifier_test_with_the_forest_returns_c2st() -> None:
    """Pins that the networks' C2ST differs from agreement's in its classifier alone,
    seeded as agreement.c2st seeds its forest and its folds.
    """
    candidate, reference = _halves(np.random.default_rng(0), s=200)
    seeds = np.random.default_rng(1)
    forest = RandomForestClassifier(random_state=int(seeds.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seeds.integers(2**32)))
    _, accuracy, _ = forms.classifierTest(forest, candidate, reference, folds)
    assert accuracy == agreement.c2st(candidate, reference, np.random.default_rng(1))


def test_the_classifier_test_scores_disjoint_samples_1_by_both_statistics() -> None:
    candidate, reference = _halves(np.random.default_rng(0), s=200)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    forest = RandomForestClassifier(random_state=0)
    auc, accuracy, seconds = forms.classifierTest(forest, candidate, reference + 100, folds)
    assert (auc, accuracy) == (1.0, 1.0)
    assert seconds > 0


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def _equalChains() -> np.ndarray:
    """Four copies of one chain, so every split's halves hold the same draws."""
    draws = np.random.default_rng(0).standard_normal((50, 2))  # (s, p)
    return np.stack([draws] * 4)  # (4, s, p)


# equal halves score 0 by every metric per parameter but the PIT distance,
# whose floor on equal samples is 1/(2s'), here 1/100, since a half holds 50 draws twice
EQUAL_HALVES = {'w1': 0.0, 'pit': 0.01, 'mean_difference': 0.0, 'sigma_ratio': 0.0}


def test_four_equal_chains_score_their_floor_at_the_null_by_every_metric_per_parameter() -> None:
    table = forms.scoreNull(_equalChains(), ['a', 'b'], np.random.default_rng(1))
    per_parameter = table[table['metric'].isin(forms.PER_PARAMETER)]
    floors = per_parameter['metric'].map(EQUAL_HALVES).to_numpy()  # (8,)
    for split in ('null_0', 'null_1', 'null_2'):
        assert per_parameter[split].to_numpy() == pytest.approx(floors)


# a sample against its own copy moved by 0.2 reference SDs scores 0.2 by W1
# and by the absolute mean difference, and against its copy scaled by 1.1 either way,
# log 1.1 = 0.0953 by the absolute log sigma ratio
SIZED_SCORES = [
    pytest.param('w1', 'shift', 0.2, 0.2, id='W1 of a shift'),
    pytest.param('mean_difference', 'shift', 0.2, 0.2, id='the mean difference of a shift'),
    pytest.param('sigma_ratio', 'inflate', 1.1, 0.0953, id='the sigma ratio of an inflation'),
    pytest.param('sigma_ratio', 'deflate', 1.1, 0.0953, id='the sigma ratio of a deflation'),
]


@pytest.mark.parametrize(('metric', 'axis', 'size', 'score'), SIZED_SCORES)
def test_four_equal_chains_score_a_known_change_by_its_size(
    metric: str, axis: forms.Axis, size: float, score: float
) -> None:
    """Pins that the change falls on the candidate half, averaged over the three splits,
    and that a signed metric is read by its size.
    """
    table = forms.scoreAxis(_equalChains(), ['a', 'b'], axis, (size,), np.random.default_rng(1))
    scores = table.loc[table['metric'] == metric, 'score']
    assert scores.to_numpy() == pytest.approx([score, score], abs=1e-4)


def test_a_joint_axis_is_read_by_the_classifiers_alone_with_each_fits_cpu_seconds() -> None:
    table = forms.scoreAxis(_equalChains(), ['a', 'b'], 'permute', (1.0,), np.random.default_rng(1))
    fits = table.groupby(table['metric'].str.split('_').str[0])['cpu_seconds']
    assert set(table['metric']) == {
        f'{classifier}_{statistic}'
        for classifier in forms.CLASSIFIERS
        for statistic in ('auc', 'accuracy')
    }
    assert (fits.nunique() == 1).all()
    assert (table['cpu_seconds'] > 0).all()


# =====================================================================================
# the suite's table
# =====================================================================================


def _writeWork(work: Path, problems: list[str]) -> None:
    """Each task's null table and its W1 and forest rows on every axis,
    and an extension of shift for task 0.
    """
    for task, problem in enumerate(problems):
        null = pd.DataFrame(
            {'problem': [problem] * 2, 'metric': ['w1', 'forest_auc'], 'parameter': ['x', None]}
            | {'null_0': [0.1, 0.5], 'null_1': [0.2, 0.5], 'null_2': [float(task)] * 2}
        )
        (work / 'null').mkdir(parents=True, exist_ok=True)
        null.to_parquet(work / 'null' / f'{task}.parquet')
        for axis in typing.get_args(forms.Axis):
            scores = pd.DataFrame(
                {'problem': [problem] * 2, 'axis': [axis] * 2, 'size': [1.0] * 2}
                | {'metric': ['w1', 'forest_auc'], 'parameter': ['x', None]}
                | {'score': [0.5, 0.6], 'cpu_seconds': [np.nan, 1.0]}
            )
            (work / axis).mkdir(exist_ok=True)
            scores.to_parquet(work / axis / f'{task}.parquet')
    extension = scores.assign(problem=problems[0], axis='shift', size=0.8)
    extension.to_parquet(work / 'shift' / '0-0.8.parquet')


def test_collect_joins_each_score_to_its_problems_null_with_the_extension(tmp_path: Path) -> None:
    pd.DataFrame({'id': ['a', 'b']}).to_csv(tmp_path / 'problems.csv', index=False)
    _writeWork(tmp_path / 'work', ['a', 'b'])
    forms.collect(tmp_path / 'problems.csv', tmp_path / 'work', tmp_path / 'scores.parquet')
    table = pd.read_parquet(tmp_path / 'scores.parquet')
    assert len(table) == 2 * 12 * 2 + 2
    assert table.groupby('problem')['null_2'].agg(set).to_dict() == {'a': {0.0}, 'b': {1.0}}


def test_collect_joins_a_joint_axis_whose_rows_name_no_parameter(tmp_path: Path) -> None:
    """Only the classifiers read a joint axis, so no row of its table names a parameter,
    and every row still finds its null.
    """
    pd.DataFrame({'id': ['a']}).to_csv(tmp_path / 'problems.csv', index=False)
    _writeWork(tmp_path / 'work', ['a'])
    null = forms.scoreNull(_equalChains(), ['x', 'y'], np.random.default_rng(1))
    null.insert(0, 'problem', 'a')
    null.to_parquet(tmp_path / 'work' / 'null' / '0.parquet')
    permuted = forms.scoreAxis(
        _equalChains(), ['x', 'y'], 'permute', (1.0,), np.random.default_rng(1)
    )
    permuted.insert(0, 'problem', 'a')
    permuted.to_parquet(tmp_path / 'work' / 'permute' / '0.parquet')
    forms.collect(tmp_path / 'problems.csv', tmp_path / 'work', tmp_path / 'scores.parquet')
    table = pd.read_parquet(tmp_path / 'scores.parquet')
    joint = table[table['axis'] == 'permute']
    assert len(joint) == 6
    assert joint[['null_0', 'null_1', 'null_2']].notna().all(axis=None)


def test_collect_fails_on_a_missing_task(tmp_path: Path) -> None:
    pd.DataFrame({'id': ['a', 'b']}).to_csv(tmp_path / 'problems.csv', index=False)
    _writeWork(tmp_path / 'work', ['a', 'b'])
    (tmp_path / 'work' / 'copula' / '1.parquet').unlink()
    with pytest.raises(FileNotFoundError, match='copula'):
        forms.collect(tmp_path / 'problems.csv', tmp_path / 'work', tmp_path / 'scores.parquet')


# =====================================================================================
# the verdict
# =====================================================================================

# a cell's interval of the first method's lead in points, read with a margin of 5:
# version 1's leads as the design reads them, and the edges of each verdict
CELLS = [
    pytest.param(1.8, 7.2, 'inconclusive', id='the network on permute 0.25: inconclusive'),
    pytest.param(5.4, 16.8, 'better', id='the network on permute 0.25, p <= 5: better'),
    pytest.param(7.8, 9.5, 'better', id='the PIT distance on sharpen 0.25: better'),
    pytest.param(-22.4, -20.1, 'worse', id='the PIT distance on inflate 1.1: W1 better'),
    pytest.param(5.0, 6.0, 'better', id='a lower end at the margin: better'),
    pytest.param(-6.0, -5.0, 'worse', id='an upper end at minus the margin: worse'),
    pytest.param(-4.9, 4.9, 'equivalent', id='within the margins: equivalent'),
    pytest.param(-5.0, 1.0, 'inconclusive', id='a lower end at minus the margin: inconclusive'),
    pytest.param(-8.0, 8.0, 'inconclusive', id='wider than the margins: inconclusive'),
]


@pytest.mark.parametrize(('low', 'high', 'verdict'), CELLS)
def test_a_cell_reads_its_interval_against_a_margin_of_5(
    low: float, high: float, verdict: str
) -> None:
    assert forms.readCell(low, high) == verdict


# an axis's verdict from its cells' verdicts, read on the first method of the pair
AXES = [
    pytest.param(['equivalent', 'better', 'inconclusive'], 'better', id='better at some size'),
    pytest.param(['inconclusive', 'worse', 'equivalent'], 'worse', id='worse at some size'),
    pytest.param(['equivalent'] * 6, 'equivalent', id='equivalent at every size'),
    pytest.param(['better', 'worse', 'equivalent'], 'inconclusive', id='a split'),
    pytest.param(
        ['equivalent', 'inconclusive'], 'inconclusive', id='no win and not all equivalent'
    ),
]


@pytest.mark.parametrize(('cells', 'verdict'), AXES)
def test_an_axis_reads_better_at_some_size_and_worse_at_none(
    cells: list[str], verdict: str
) -> None:
    assert forms.readAxis(cells) == verdict


# on shift 0.1, problem a's intercept rises above its largest null and its SD only reaches it,
# and its forest rises above its nulls; problem b's two first fixed effects and its correlation
# rise above theirs, while SDO and shape, fixed effects despite their names, and sigma do not,
# and its forest stays below its largest null
HAND_SCORES = [
    ('a', 'w1', 'Intercept', 0.5, 0.1, 0.2, 0.3),
    ('a', 'w1', 'sd[g]', 0.3, 0.1, 0.3, 0.2),
    ('a', 'forest_auc', None, 0.6, 0.5, 0.52, 0.55),
    ('b', 'w1', 'x', 0.4, 0.1, 0.1, 0.1),
    ('b', 'w1', 'x:y', 0.4, 0.1, 0.1, 0.1),
    ('b', 'w1', 'SDO', 0.05, 0.1, 0.1, 0.1),
    ('b', 'w1', 'shape', 0.05, 0.1, 0.1, 0.1),
    ('b', 'w1', 'sigma', 0.05, 0.1, 0.1, 0.1),
    ('b', 'w1', 'cor[g][a,b]', 0.4, 0.1, 0.1, 0.1),
    ('b', 'forest_auc', None, 0.54, 0.5, 0.55, 0.51),
]
HAND_COLUMNS = ['problem', 'metric', 'parameter', 'score', 'null_0', 'null_1', 'null_2']

# problem a has 2 parameters and b 6, so they fall in the p bins 2-5 and 6-15
HAND_SHARES = {
    ('all', 'a', 'w1'): 50.0,
    ('all', 'a', 'forest_auc'): 100.0,
    ('all', 'b', 'w1'): 50.0,
    ('all', 'b', 'forest_auc'): 0.0,
    ('fixed_effect', 'a', 'w1'): 100.0,
    ('sd', 'a', 'w1'): 0.0,
    ('fixed_effect', 'b', 'w1'): 50.0,
    ('sd', 'b', 'w1'): 0.0,
    ('correlation', 'b', 'w1'): 100.0,
    ('p_2_5', 'a', 'w1'): 50.0,
    ('p_2_5', 'a', 'forest_auc'): 100.0,
    ('p_6_15', 'b', 'w1'): 50.0,
    ('p_6_15', 'b', 'forest_auc'): 0.0,
}


def _sharesByCell(shares: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    cells = zip(shares['subgroup'], shares['problem'], shares['metric'], shares['share'])
    return {(subgroup, problem, metric): share for subgroup, problem, metric, share in cells}


def test_a_problem_counts_by_its_share_of_parameters_above_their_largest_null_per_subgroup() -> (
    None
):
    """The classes subdivide the parameters, so a classifier's share has none."""
    table = pd.DataFrame(HAND_SCORES, columns=HAND_COLUMNS).assign(axis='shift', size=0.1)
    shares = forms.detectionShares(table)
    assert _sharesByCell(shares) == HAND_SHARES


# on shift 0.1 the PIT distance leads W1 by 50 points on both problems,
# and on shift 0.2 by 0 on a and 10 on b, whose resampled means 0, 5 and 10 come with
# probabilities 1/4, 1/2 and 1/4, so the 2.5% and 97.5% percentiles are 0 and 10
HAND_LEADS = [
    ('a', 0.1, 'pit', 100.0),
    ('a', 0.1, 'w1', 50.0),
    ('b', 0.1, 'pit', 100.0),
    ('b', 0.1, 'w1', 50.0),
    ('a', 0.2, 'pit', 50.0),
    ('a', 0.2, 'w1', 50.0),
    ('b', 0.2, 'pit', 60.0),
    ('b', 0.2, 'w1', 50.0),
]


def test_a_cells_lead_is_the_mean_paired_difference_with_its_bootstrap_interval() -> None:
    shares = pd.DataFrame(HAND_LEADS, columns=['problem', 'size', 'metric', 'share'])
    shares = shares.assign(subgroup='all', axis='shift')
    cells = forms.compareCells(shares, 'pit', 'w1', np.random.default_rng(0))
    read = cells.set_index('size')[['lead', 'low', 'high', 'verdict']]
    assert read.loc[0.1].tolist() == [50.0, 50.0, 50.0, 'better']
    assert read.loc[0.2].tolist() == [5.0, 0.0, 10.0, 'inconclusive']


# each axis's rates of the PIT distance and W1 over its six sizes
HAND_CURVES = [
    ('shift', [5, 20, 50, 80, 95, 100], [5, 20, 50, 80, 95, 100]),
    ('inflate', [30, 50, 70, 90, 100, 100], [30, 50, 70, 90, 100, 100]),
    ('stuck', [0, 20, 40, 60, 80, 100], [0, 5, 10, 15, 20, 20]),
    ('copula', [1, 5, 10, 20, 30, 40], [1, 5, 10, 20, 30, 40]),
    ('skew', [20, 25, 30, 35, 40, 50], [20, 25, 30, 35, 40, 50]),
]

# the curve averaged over the pair must pass from below 10% to above 90%,
# else the axis gains one more doubling at each end it falls short of,
# for a factor of the SD a doubling of its excess over 1, and never past a share axis's cap
EXTENSIONS = [
    ('inflate', 1.00625),
    ('stuck', 0.32),
    ('skew', 0.015625),
    ('skew', 2.0),
]


def _tabulateCurves() -> pd.DataFrame:
    rows = []
    for axis, pit_rates, w1_rates in HAND_CURVES:
        for metric, rates in (('pit', pit_rates), ('w1', w1_rates)):
            for size, rate in zip(forms.SIZES[axis], rates):
                rows.append((axis, size, metric, rate))
    return pd.DataFrame(rows, columns=['axis', 'size', 'metric', 'rate']).assign(subgroup='all')


def test_an_axis_whose_averaged_rate_misses_10_or_90_percent_gains_a_doubling_at_that_end() -> None:
    """Stuck: the PIT distance alone passes 90%, but the pair's average stops at 60.
    Copula: it stops at 40 but is capped at a share of 1.
    """
    assert sorted(forms.extendAxes(_tabulateCurves(), 'pit', 'w1')) == sorted(EXTENSIONS)


def _tabulateShares(extension: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    """One problem whose shares are the hand curves' rates, so each interval is its lead,
    with the extension's rows of the PIT distance and W1.
    """
    table = _tabulateCurves().rename(columns={'rate': 'share'})
    rows = []
    for axis, size, pit_share, w1_share in extension:
        rows.append((axis, size, 'pit', pit_share))
        rows.append((axis, size, 'w1', w1_share))
    extended = pd.DataFrame(rows, columns=['axis', 'size', 'metric', 'share'])
    return pd.concat([table, extended.assign(subgroup='all')]).assign(problem='a')


def test_a_pair_fails_on_an_extension_it_asks_for_and_nobody_scored() -> None:
    shares = _tabulateShares([])
    with pytest.raises(ValueError, match='inflate'):
        forms.readPair(shares, 'pit', 'w1', np.random.default_rng(0))


def test_a_pair_reads_the_grid_and_the_extension_its_own_rule_asks_for() -> None:
    """Shift's extension to 0.8 was asked for by another pair, so this pair does not read it.
    Stuck: the PIT distance leads by 0 to 80 points, so it is better on the axis,
    while on shift the two are equal at every size.
    """
    shares = _tabulateShares(
        [
            ('inflate', 1.00625, 30.0, 30.0),
            ('stuck', 0.32, 100.0, 20.0),
            ('skew', 0.015625, 20.0, 20.0),
            ('skew', 2.0, 50.0, 50.0),
            ('shift', 0.8, 100.0, 0.0),
        ]
    )
    cells, axes = forms.readPair(shares, 'pit', 'w1', np.random.default_rng(0))
    read = set(zip(cells['axis'], cells['size']))
    assert {('inflate', 1.00625), ('stuck', 0.32), ('skew', 2.0)} <= read
    assert ('shift', 0.8) not in read
    verdicts = dict(zip(axes['axis'], axes['verdict']))
    assert (verdicts['stuck'], verdicts['shift']) == ('better', 'equivalent')


def test_a_reference_arm_reads_the_grid_alone() -> None:
    """A reference arm decides nothing, so it asks for no extension:
    it reads neither another pair's stuck 0.32 nor fails on the inflate 1.00625 nobody scored.
    """
    shares = _tabulateShares([('stuck', 0.32, 100.0, 20.0)])
    cells, axes = forms.readGrid(shares, 'pit', 'w1', np.random.default_rng(0))
    grid = {(axis, size) for axis, _, _ in HAND_CURVES for size in forms.SIZES[axis]}
    assert set(zip(cells['axis'], cells['size'])) == grid
    verdicts = dict(zip(axes['axis'], axes['verdict']))
    assert (verdicts['stuck'], verdicts['shift']) == ('better', 'equivalent')


# problem a has 2 parameters and b 6; each classifier's one fit per problem took these
# CPU seconds, so on p 2-5 sbibm's 10 exceeds 10 times BayesFlow's 0.5,
# while the suite's medians 1.5, 7 and 1.75 stay within 10 times 1.5
HAND_SECONDS = {'a': {'forest': 1.0, 'sbibm': 10.0, 'bayesflow': 0.5}}
HAND_SECONDS['b'] = {'forest': 2.0, 'sbibm': 4.0, 'bayesflow': 3.0}
HAND_PARAMETERS = {'a': ['x', 'y'], 'b': ['x', 'y', 'z', 'u', 'v', 'w']}


def _tabulateSeconds() -> pd.DataFrame:
    rows = []
    for problem, seconds in HAND_SECONDS.items():
        for parameter in HAND_PARAMETERS[problem]:
            rows.append((problem, 'w1', parameter, np.nan))
        for classifier, cpu_seconds in seconds.items():
            rows.append((problem, f'{classifier}_auc', None, cpu_seconds))
            rows.append((problem, f'{classifier}_accuracy', None, cpu_seconds))
    return pd.DataFrame(rows, columns=['problem', 'metric', 'parameter', 'cpu_seconds'])


def test_a_classifier_counts_within_10_times_the_cheapest_median_cpu_time() -> None:
    ceiling = forms.checkCeiling(_tabulateSeconds())
    within = dict(zip(zip(ceiling['subgroup'], ceiling['classifier']), ceiling['within']))
    assert within == {
        ('all', 'forest'): True,
        ('all', 'sbibm'): True,
        ('all', 'bayesflow'): True,
        ('p_2_5', 'forest'): True,
        ('p_2_5', 'sbibm'): False,
        ('p_2_5', 'bayesflow'): True,
        ('p_6_15', 'forest'): True,
        ('p_6_15', 'sbibm'): True,
        ('p_6_15', 'bayesflow'): True,
    }


# each pair's verdict on its first method, per subgroup and axis
HAND_VERDICTS = [
    ('pit', 'w1', 'all', 'sharpen', 'better'),
    ('pit', 'w1', 'all', 'inflate', 'worse'),
    ('pit', 'w1', 'sd', 'shift', 'inconclusive'),
    ('pit', 'w1', 'all', 'skew', 'equivalent'),
    ('forest_auc', 'sbibm_auc', 'all', 'skew', 'better'),
    ('forest_auc', 'sbibm_auc', 'p_2_5', 'permute', 'worse'),
    ('forest_auc', 'sbibm_auc', 'p_6_15', 'shrink', 'worse'),
]


def _listHandWins(ceiling: pd.DataFrame) -> set[tuple[str, str, str, str]]:
    verdicts = pd.DataFrame(
        HAND_VERDICTS, columns=['first', 'second', 'subgroup', 'axis', 'verdict']
    )
    wins = forms.listWins(verdicts, ceiling)
    return set(zip(wins['method'], wins['rival'], wins['subgroup'], wins['axis']))


def test_a_win_is_a_better_for_the_first_method_or_a_worse_for_the_second() -> None:
    """Every classifier lies within the ceiling, so each better and each worse counts,
    while an inconclusive or equivalent axis is nobody's win.
    """
    ceiling = pd.DataFrame(
        [('all', 'sbibm', True), ('p_2_5', 'sbibm', True), ('p_6_15', 'sbibm', True)],
        columns=['subgroup', 'classifier', 'within'],
    )
    assert _listHandWins(ceiling) == {
        ('pit', 'w1', 'all', 'sharpen'),
        ('w1', 'pit', 'all', 'inflate'),
        ('forest_auc', 'sbibm_auc', 'all', 'skew'),
        ('sbibm_auc', 'forest_auc', 'p_2_5', 'permute'),
        ('sbibm_auc', 'forest_auc', 'p_6_15', 'shrink'),
    }


def test_a_classifiers_win_counts_only_where_it_lies_within_the_ceiling() -> None:
    """sbibm's network costs too much on p 6-15, so its win on shrink there drops,
    while its win on p 2-5 and the forest's suite-wide win stay.
    """
    ceiling = pd.DataFrame(
        [('all', 'sbibm', False), ('p_2_5', 'sbibm', True), ('p_6_15', 'sbibm', False)],
        columns=['subgroup', 'classifier', 'within'],
    )
    assert _listHandWins(ceiling) == {
        ('pit', 'w1', 'all', 'sharpen'),
        ('w1', 'pit', 'all', 'inflate'),
        ('forest_auc', 'sbibm_auc', 'all', 'skew'),
        ('sbibm_auc', 'forest_auc', 'p_2_5', 'permute'),
    }


# =====================================================================================
# the continuity with version 1
# =====================================================================================

# version 1's rows of problem a on two shared cells and on shift 0.5, which version 2 drops,
# and of problem b, which the pilot leaves out; W1 detects shift 0.05 and the PIT distance
# misses inflate 1.1
VERSION_1 = [
    ('a', 'w1', 'x', 'shift', 0.05, 0.5, 0.1, 0.2, 0.3),
    ('a', 'pit', 'x', 'inflate', 1.1, 0.05, 0.1, 0.1, 0.1),
    ('a', 'w1', 'x', 'shift', 0.5, 0.05, 0.1, 0.1, 0.1),
    ('b', 'w1', 'x', 'shift', 0.05, 0.05, 0.1, 0.1, 0.1),
]
VERSION_COLUMNS = ['problem', 'metric', 'parameter', 'perturbation', 'size', 'score']
VERSION_COLUMNS += ['null_0', 'null_1', 'null_2']


def _tabulateVersions(w1_score: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Version 1's table and version 2's rows of problem a, its W1 on shift 0.05 at the score."""
    version_1 = pd.DataFrame(VERSION_1, columns=VERSION_COLUMNS)
    table = version_1[(version_1['problem'] == 'a') & (version_1['size'] != 0.5)]
    table = table.rename(columns={'perturbation': 'axis'})
    table.loc[table['metric'] == 'w1', 'score'] = w1_score
    return version_1, table


def test_version_2_passes_the_continuity_check_with_version_1s_rates() -> None:
    version_1, table = _tabulateVersions(0.5)
    rates = forms.checkContinuity(table, version_1)
    read = dict(zip(zip(rates['axis'], rates['metric']), rates['version_2']))
    assert read == {('shift', 'w1'): 100.0, ('inflate', 'pit'): 0.0}


def test_version_2_fails_the_continuity_check_once_a_shared_cells_rate_moves() -> None:
    version_1, table = _tabulateVersions(0.25)
    with pytest.raises(ValueError, match='shift'):
        forms.checkContinuity(table, version_1)
