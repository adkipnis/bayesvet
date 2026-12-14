"""Tests the seams of the tuning: the candidates, the folds and the setup lock, the scoring of a
round, the table of a round, the bound and the picks, and the test. Run by hand from the repo root:

    uv run --group experiments pytest experiments/tuning
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# tuning.py and forms.py are scripts, not package modules
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / 'forms'))

import forms
import tuning

# =====================================================================================
# the networks
# =====================================================================================


def _read_stop(network: MLPClassifier) -> tuple[float | None, int, int]:
    """The share held out to stop on (None for the training loss), the epochs a stall may last and
    the epochs at most.
    """
    held_out = network.validation_fraction if network.early_stopping else None
    return held_out, network.n_iter_no_change, network.max_iter


# #19's schedules: what each stops on, how long a stall may last, the epochs at most, the learning
# rate and the batch
SOURCES = [
    pytest.param('sbibm', None, 10, 10_000, 1e-3, 200, id='sbibm: the training loss'),
    pytest.param('scikit_learn', None, 10, 200, 1e-3, 200, id='scikit-learn: the training loss'),
    pytest.param('sbi', 0.1, 50, 1_000, 1e-3, 200, id='sbi: the accuracy on a held-out 10%'),
    pytest.param('bayesflow', 0.2, 5, 100, 5e-4, 128, id='bayesflow: on a held-out 20%'),
]


@pytest.mark.parametrize(
    ('schedule', 'held_out', 'stall', 'epochs', 'learning_rate', 'batch'), SOURCES
)
def test_a_schedule_stops_and_steps_as_its_source(
    schedule: tuning.Schedule,
    held_out: float | None,
    stall: int,
    epochs: int,
    learning_rate: float,
    batch: int,
) -> None:
    network = tuning.Network('fixed', 1, schedule).build(p=3, seed=0)
    assert _read_stop(network) == (held_out, stall, epochs)
    assert (network.learning_rate_init, network.batch_size) == (learning_rate, batch)


def test_the_grid_crosses_two_widths_two_depths_and_four_schedules() -> None:
    """A network's name seeds its weights and names its tables, so no two networks share one."""
    crossings = {
        (network.build(p=3, seed=0).hidden_layer_sizes, network.schedule) for network in tuning.GRID
    }
    shapes = [(100,), (100, 100), (30,), (30, 30)]
    assert crossings == {(shape, schedule) for shape in shapes for schedule in tuning.SCHEDULES}
    assert len({network.name for network in tuning.GRID}) == 16


def test_sbibms_network_is_the_published_one() -> None:
    """Pins the baseline to sbibm 1.1.0's network: two layers of ten units per parameter, trained
    until the training loss stalls (https://github.com/sbi-benchmark/sbibm/blob/v1.1.0/sbibm/metrics/
    c2st.py). scikit-learn's batch of 'auto' takes min(200, rows), and every training fold of the
    suite holds more than 200 rows.
    """
    network = tuning.Network('per_parameter', 2, 'sbibm').build(p=7, seed=0)
    published = MLPClassifier(
        activation='relu',
        hidden_layer_sizes=(70, 70),
        max_iter=10_000,
        solver='adam',
        random_state=0,
        batch_size=200,
    )
    assert network.get_params() == published.get_params()


# =====================================================================================
# the forests
# =====================================================================================


def test_the_default_forest_is_scikit_learns() -> None:
    forest = tuning.Forest()
    default = RandomForestClassifier(random_state=0)
    assert forest.name == 'forest'
    assert forest.build(p=3, seed=0).get_params() == default.get_params()


# each change of a forest: its field, its value, scikit-learn's setting and its value
CHANGES = [
    pytest.param('trees', 500, 'n_estimators', 500, id="ranger's 500 trees"),
    pytest.param('features', 'all', 'max_features', None, id='every parameter per split'),
    pytest.param('leaf', 5, 'min_samples_leaf', 5, id='leaves of at least 5 draws'),
]


@pytest.mark.parametrize(('field', 'value', 'setting', 'level'), CHANGES)
def test_a_change_of_a_forest_moves_one_setting_of_the_default(
    field: str, value: object, setting: str, level: object
) -> None:
    changed = tuning.Forest(**{field: value}).build(p=3, seed=0).get_params()
    default = tuning.Forest().build(p=3, seed=0).get_params()
    assert changed[setting] == level
    del changed[setting], default[setting]
    assert changed == default


def test_each_of_the_20_networks_and_5_forests_is_found_by_a_name_of_its_own() -> None:
    """A candidate's name seeds its weights and names its tables, so no two candidates share one."""
    names = [candidate.name for candidate in tuning.CANDIDATES]
    networks = [name for name in names if isinstance(tuning.find_classifier(name), tuning.Network)]
    assert (len(networks), len(set(names))) == (20, 25)
    assert [tuning.find_classifier(name) for name in names] == list(tuning.CANDIDATES)


# =====================================================================================
# the folds and the setup lock
# =====================================================================================


def _draw_suite() -> pd.Series:
    """The parameters of 37 problems in 19 tables of one to three problems each, six tables per bin
    of p, and one table with a problem of p 3 and one of p 10.
    """
    p = {}
    for bin_p in (3, 10, 20):
        for table in range(6):
            for problem in range(1 + table % 3):
                p[f'lme4/{bin_p}-{table}/{problem}'] = bin_p
    p['lme4/mixed/0'] = 3
    p['lme4/mixed/1'] = 10
    return pd.Series(p)


def _name_tables(folds: pd.Series, fold: int) -> set[str]:
    return {problem.rsplit('/', 1)[0] for problem in folds.index[folds == fold]}


def test_no_table_falls_in_both_folds() -> None:
    """A problem's table shares data with its other problems, so it would leak across the folds."""
    p = _draw_suite()
    folds = tuning.draw_folds(p)
    assert set(folds) == {0, 1}
    assert not _name_tables(folds, 0) & _name_tables(folds, 1)
    # the folds keep the order of the suite, and they are fixed before the first run, so the lock
    # can refuse changed ones
    assert folds.index.tolist() == p.index.tolist()
    assert folds.equals(tuning.draw_folds(_draw_suite()))


def test_each_bin_of_p_splits_in_half_up_to_its_largest_table() -> None:
    """The score weighs the bins alike, so each fold needs about half of every bin."""
    p = _draw_suite()
    folds = tuning.draw_folds(p)
    counts = pd.crosstab(forms.bin_problems(p), folds)
    assert (counts[0] - counts[1]).abs().max() <= 3


def test_the_lock_records_the_setup_at_the_first_run_and_passes_it_later(tmp_path: Path) -> None:
    """The later run raises nothing, since its setup is the recorded one."""
    path = tmp_path / 'setup.json'
    tuning.lock_setup({'sizes': (0.25, 0.5)}, path)
    tuning.lock_setup({'sizes': (0.25, 0.5)}, path)


def test_the_lock_refuses_a_changed_setup(tmp_path: Path) -> None:
    path = tmp_path / 'setup.json'
    tuning.lock_setup({'sizes': (0.25, 0.5)}, path)
    with pytest.raises(ValueError, match='setup'):
        tuning.lock_setup({'sizes': (0.25, 1.0)}, path)


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def _draw_chains() -> np.ndarray:
    """Four chains of 50 draws of two correlated parameters."""
    normal = np.random.default_rng(0).standard_normal((4, 50, 2))  # (4, s, p)
    return np.stack([normal[..., 0], normal[..., 0] + normal[..., 1]], axis=-1)  # (4, s, p)


# the changes of the sparse arm: the eight marginal changes, permute and shrink
SPARSE = [
    'shift',
    'inflate',
    'deflate',
    'flatten',
    'sharpen',
    'heavier',
    'lighter',
    'skew',
    'permute',
    'shrink',
]


@pytest.mark.parametrize('axis', SPARSE)
def test_a_sparse_change_leaves_every_column_but_the_drawn_one_as_it_was(axis: str) -> None:
    normal = np.random.default_rng(0).standard_normal((2, 200, 3))  # (2, s, 3)
    candidate, reference = normal.cumsum(axis=2)  # (s, 3) each, with correlated columns
    size = tuning.SIZES[axis][3]
    changed = tuning.perturb_column(candidate, reference, axis, size, 1, np.random.default_rng(1))
    assert np.array_equal(changed[:, [0, 2]], candidate[:, [0, 2]])
    assert not np.array_equal(changed[:, 1], candidate[:, 1])


def test_the_sparse_arm_draws_one_sd_of_each_problem_the_same_on_every_call() -> None:
    """Twenty problems draw both SDs, but never the fixed effect or the correlation."""
    parameters = ['beta[1]', 'sd[group]', 'cor[group]', 'sigma']
    drawn = set()
    for index in range(20):
        drawn.add(parameters[tuning.draw_column(parameters, f'lme4/table/{index}')])
    assert drawn == {'sd[group]', 'sigma'}
    assert tuning.draw_column(parameters, 'a') == tuning.draw_column(parameters, 'a')


# the names of the two parameters, a fixed effect and the residual SD
PARAMETERS = ['beta[1]', 'sigma']


@dataclass(frozen=True)
class _Guess:
    """A stand-in for a candidate that guesses each label at random, so a round runs in seconds."""

    name: str

    def build(self, p: int, seed: int) -> DummyClassifier:
        return DummyClassifier(strategy='stratified', random_state=seed)


def test_a_rerun_of_a_round_reproduces_every_auc() -> None:
    """A preempted task reruns, and its table must not change. A forest of one tree reads the
    changed draws, which a guess would not.
    """
    forest = [tuning.Forest(trees=1)]
    first = tuning.score_problem(_draw_chains(), PARAMETERS, 'a', 'sparse', forest)
    rerun = tuning.score_problem(_draw_chains(), PARAMETERS, 'a', 'sparse', forest)
    assert first['auc'].tolist() == rerun['auc'].tolist()


# the C2STs of each candidate in a round
ROUNDS = [
    pytest.param('nulls', 3, id='nulls: the three chain splits'),
    pytest.param('changes', 246, id="changes: the 82 sizes of forms' grid and its extension"),
    pytest.param('draws', 249, id='draws: the nulls and the changes on fewer draws'),
    pytest.param('timing', 3, id='timing: three C2STs on normal draws'),
    pytest.param('sparse', 207, id='sparse: the 69 sizes of its ten changes'),
]


@pytest.mark.parametrize(('round', 'c2sts'), ROUNDS)
def test_a_round_scores_each_candidate_by_its_c2sts(round: tuning.Round, c2sts: int) -> None:
    guesses = [_Guess('one'), _Guess('two')]
    table = tuning.score_problem(_draw_chains(), PARAMETERS, 'a', round, guesses)
    assert table.groupby('classifier').size().to_dict() == {'one': c2sts, 'two': c2sts}


# =====================================================================================
# the table of a round
# =====================================================================================


def _write_work(work: Path, candidates: list[str], setups: tuple[str, ...] = ('x', 'x')) -> None:
    """Writes the table of one problem per setup into the directory of each candidate, or into
    the round's own if it names none. The tables of problem 1 carry the second setup.
    """
    directories = [work / candidate for candidate in candidates] or [work]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        for task, setup in enumerate(setups):
            table = pd.DataFrame({'problem': [task], 'auc': [0.5], 'setup': [setup]})
            table.to_parquet(directory / f'{task}.parquet')


# the folds of the two problems that _write_work writes
FOLDS = pd.Series(0, index=['a', 'b'], name='fold')

# the directories of a round's tasks, and the tables they hold
LAYOUTS = [
    pytest.param(['one', 'two'], 4, id='the changes: one directory per candidate'),
    pytest.param([], 2, id='the nulls and the arms: one directory for the round'),
]


@pytest.mark.parametrize(('candidates', 'tables'), LAYOUTS)
def test_collect_joins_every_task_of_a_round(
    tmp_path: Path, candidates: list[str], tables: int
) -> None:
    _write_work(tmp_path, candidates)
    assert len(tuning.collect(tmp_path, FOLDS)) == tables


def test_collect_fails_on_a_missing_task(tmp_path: Path) -> None:
    _write_work(tmp_path, ['one', 'two'])
    (tmp_path / 'two' / '1.parquet').unlink()
    with pytest.raises(FileNotFoundError, match='two'):
        tuning.collect(tmp_path, FOLDS)


def test_collect_fails_on_tables_of_two_setups(tmp_path: Path) -> None:
    """Results are compared only under one setup."""
    _write_work(tmp_path, ['one', 'two'], setups=('x', 'y'))
    with pytest.raises(ValueError, match='setups'):
        tuning.collect(tmp_path, FOLDS)


# a dropped problem's task: its changes wrote no table, but its nulls did
DROPS = [
    pytest.param(False, id="the changes: the dropped problem's table is missing"),
    pytest.param(True, id="the nulls: the dropped problem's table is there"),
]


@pytest.mark.parametrize('written', DROPS)
def test_collect_skips_the_task_of_a_dropped_problem(tmp_path: Path, written: bool) -> None:
    """The study drops a problem for every candidate, so all are compared on the same problems."""
    _write_work(tmp_path, ['one'], setups=('x', 'x', 'x'))
    if not written:
        (tmp_path / 'one' / '1.parquet').unlink()
    folds = pd.Series(0, index=['a', tuning.DROPPED[0], 'b'], name='fold')
    table = tuning.collect(tmp_path, folds)
    assert list(table['problem']) == [0, 2]


# =====================================================================================
# the bound and the picks
# =====================================================================================


def _tabulate_null_seconds(classifier: str, offset: float) -> pd.DataFrame:
    """The nulls of seven problems of p 3, whose 21 C2STs take 0, 10, ..., 200 CPU seconds plus the
    offset, and a perturbation of 10,000 seconds that the bound ignores.
    """
    null = pd.DataFrame(
        {
            'classifier': classifier,
            'problem': [f'problem {index // 3}' for index in range(21)],
            'p': 3,
            'axis': 'null',
            'cpu_seconds': [10.0 * index + offset for index in range(21)],
        }
    )
    permuted = null.iloc[:1].assign(axis='permute', cpu_seconds=10_000.0)
    return pd.concat([null, permuted], ignore_index=True)


def test_a_candidate_lies_within_the_bound_up_to_180_seconds_at_the_90th_percentile() -> None:
    """The 90th percentile of 0, 10, ..., 200 is 180. The changes project from each problem's mean
    null: 246 C2STs of a problem at 1/3 of its three nulls' seconds, so 2,100 seconds of nulls
    project 2,100 * 82 / 3,600 = 47.83 hours, and 2,121 seconds 48.31 hours.
    """
    table = pd.concat([_tabulate_null_seconds('a', 0.0), _tabulate_null_seconds('b', 1.0)])
    bound = tuning.check_bound(table).set_index('classifier')
    assert bound['bin'].tolist() == ['p_2_5', 'p_2_5']
    assert bound['seconds'].to_dict() == pytest.approx({'a': 180.0, 'b': 181.0})
    assert bound['within'].to_dict() == {'a': True, 'b': False}
    assert bound['hours'].to_dict() == pytest.approx({'a': 47.8333, 'b': 48.3117}, abs=1e-4)


def _tabulate_problem(
    classifier: str,
    problem: str,
    null: float,
    aucs: dict[str, dict[float, float]],
    seconds: float,
    p: int = 3,
) -> pd.DataFrame:
    """Three null C2STs of a problem at one AUC, and each size of each change on three splits at
    its AUC. Every C2ST takes the same CPU seconds.
    """
    cells = [('null', math.nan, null)]
    for axis, sizes in aucs.items():
        for size, auc in sizes.items():
            cells.append((axis, size, auc))
    rows = []
    for axis, size, auc in cells:
        for split in range(3):
            rows.append(
                {
                    'classifier': classifier,
                    'problem': problem,
                    'p': p,
                    'axis': axis,
                    'size': size,
                    'split': split,
                    'auc': auc,
                    'cpu_seconds': seconds,
                }
            )
    return pd.DataFrame(rows)


# the problem of p 10 sits alone in its bin, so some resamples of the ties draw no problem there
@pytest.mark.filterwarnings('ignore:invalid value encountered in divide')
def test_a_score_averages_the_sizes_then_the_changes_then_the_problems_of_each_bin() -> None:
    """Network a detects one of the two sizes of permute and the one size of shrink over its own
    nulls on the three problems of p 3, so it scores (50 + 100) / 2 = 75 there, not 2/3 of the
    sizes. Its nulls lie above every AUC on the problem of p 10, so its score is (75 + 0) / 2.
    Network b's nulls lie above on every problem, so it detects nothing. Network a's median CPU
    seconds are 2 in the bin of p 2-5 and 10 in the bin of p 6-15, so its speed is 6.
    """
    aucs = {'permute': {0.25: 0.5, 0.5: 0.6}, 'shrink': {0.5: 0.6}}
    a, b = 'scikit_learn-fixed-1', 'sbibm-fixed-1'
    tables = [
        _tabulate_problem(a, 'lme4/0/0', null=0.55, aucs=aucs, seconds=1.0),
        _tabulate_problem(a, 'lme4/1/0', null=0.55, aucs=aucs, seconds=2.0),
        _tabulate_problem(a, 'lme4/2/0', null=0.55, aucs=aucs, seconds=9.0),
        _tabulate_problem(a, 'lme4/3/0', null=0.7, aucs=aucs, seconds=10.0, p=10),
    ]
    for problem, p in enumerate((3, 3, 3, 10)):
        tables.append(_tabulate_problem(b, f'lme4/{problem}/0', 0.65, aucs, seconds=1.0, p=p))
    ranking = tuning.rank_candidates(pd.concat(tables)).set_index('classifier')
    assert ranking['score'].to_dict() == {a: 37.5, b: 0.0}
    assert ranking.loc[a, 'speed'] == 6.0


def _tabulate_lump(classifier: str, missed: bool, seconds: float) -> pd.DataFrame:
    """A network on 40 problems of p 3 in 31 tables, ten of them in one table, that detects permute
    on all problems or on all but that table's.
    """
    problems = [f'lme4/lump/{index}' for index in range(10)]
    problems += [f'lme4/{index}/0' for index in range(30)]
    tables = []
    for problem in problems:
        auc = 0.5 if missed and problem.startswith('lme4/lump/') else 0.6
        aucs = {'permute': {0.5: auc}}
        tables.append(_tabulate_problem(classifier, problem, 0.55, aucs, seconds))
    return pd.concat(tables)


def test_a_deficit_that_sits_in_one_table_ties_since_a_resample_may_miss_that_table() -> None:
    """The problems of a table share their data, so the bootstrap resamples tables. Network lumpy
    misses the ten problems of one table, a deficit of 25 points to network best. A resample misses
    that table with a chance of (30/31)^31 = 36%, so the interval of the deficit reaches 0, and
    lumpy ties. A resample of problems would miss all ten with a chance of about 1e-5.
    """
    best, lumpy = 'sbibm-fixed-1', 'scikit_learn-fixed-1'
    tables = [_tabulate_lump(best, False, 100.0), _tabulate_lump(lumpy, True, 1.0)]
    ranking = tuning.rank_candidates(pd.concat(tables)).set_index('classifier')
    assert ranking.loc[lumpy, 'deficit'] == 25.0
    assert ranking.loc[lumpy, 'low'] == 0.0
    assert ranking['tied'].to_dict() == {best: True, lumpy: True}


def _tabulate_network(classifier: str, missed: int, seconds: list[float]) -> pd.DataFrame:
    """A candidate on 40 problems of p 3, each in a table of its own, that detects permute on all
    but the first `missed`, taking the given CPU seconds per C2ST on each problem.
    """
    tables = []
    for problem in range(40):
        auc = 0.5 if problem < missed else 0.6
        aucs = {'permute': {0.5: auc}}
        tables.append(
            _tabulate_problem(classifier, f'lme4/{problem}/0', 0.55, aucs, seconds[problem])
        )
    return pd.concat(tables)


def test_each_kind_picks_its_fastest_candidate_within_the_bound_that_ties_with_its_best() -> None:
    """Networks best and equal detect permute on all 40 problems, at 100 and 50 CPU seconds.
    Network outside detects every problem at a median of 10 seconds, but its 90th percentile of 500
    lies beyond the bound. Both forests miss half the problems, 50 points below the networks, so
    they tie only with each other, and the default runs slower.
    """
    tables = [
        _tabulate_network('sbibm-fixed-1', 0, [100.0] * 40),
        _tabulate_network('sbi-fixed-1', 0, [50.0] * 40),
        _tabulate_network('bayesflow-fixed-1', 0, [10.0] * 30 + [500.0] * 10),
        _tabulate_network('forest', 20, [5.0] * 40),
        _tabulate_network('forest-leaf_5', 20, [3.0] * 40),
    ]
    ranking = tuning.rank_candidates(pd.concat(tables))
    assert tuning.pick_candidates(ranking) == {'mlp': 'sbi-fixed-1', 'forest': 'forest-leaf_5'}


def test_each_problem_reads_the_picks_tuned_on_the_other_fold() -> None:
    """A pick tuned on a problem would read it with the noise it was picked on."""
    folds = pd.Series([0, 1, 0], index=['lme4/a/0', 'lme4/b/0', 'lme4/c/0'])
    picks = {
        '0': {'mlp': 'mlp 0', 'forest': 'forest 0'},
        '1': {'mlp': 'mlp 1', 'forest': 'forest 1'},
        'all': {'mlp': 'mlp all', 'forest': 'forest all'},
    }
    assigned = tuning.assign_picks(folds, picks)
    assert assigned.to_dict('index') == {
        'lme4/a/0': {'mlp': 'mlp 1', 'forest': 'forest 1'},
        'lme4/b/0': {'mlp': 'mlp 0', 'forest': 'forest 0'},
        'lme4/c/0': {'mlp': 'mlp 1', 'forest': 'forest 1'},
    }


# =====================================================================================
# the test
# =====================================================================================


def _detect_from(smallest: float) -> dict[str, dict[float, float]]:
    """An AUC of 0.6 at each size of permute from the smallest on, and of 0.5 below it."""
    aucs = {}
    for size in forms.SIZES['permute']:
        aucs[size] = 0.6 if size >= smallest else 0.5
    return {'permute': aucs}


# the forest's null AUC, the smallest size it detects and the verdict on the MLP
TESTS = [
    pytest.param(
        0.5,
        0.5,
        'better',
        id='the forest detects from 1/2 on, so the MLP leads by 100 points at 1/8 and 1/4',
    ),
    pytest.param(0.5, 0.125, 'equivalent', id='both detect alike'),
    pytest.param(
        0.65,
        0.125,
        'better',
        id="the forest's nulls lie above every AUC it reaches, so it detects nothing",
    ),
]


@pytest.mark.parametrize(('null', 'smallest', 'verdict'), TESTS)
def test_the_test_reads_the_mlp_against_the_forest_by_the_rules_of_the_forms_experiment(
    null: float, smallest: float, verdict: str
) -> None:
    """On four problems, the MLP detects permute from 1/8 on over its nulls at 0.5. Every problem
    lies in the bin of p 2-5, which reads as the suite does.
    """
    tables = []
    for problem in range(4):
        tables += [
            _tabulate_problem('mlp', f'lme4/{problem}/0', 0.5, _detect_from(0.125), 8.0),
            _tabulate_problem('forest', f'lme4/{problem}/0', null, _detect_from(smallest), 5.0),
        ]
    verdicts = tuning.read_test(pd.concat(tables)).set_index('subgroup')
    assert verdicts['verdict'].to_dict() == {'all': verdict, 'p_2_5': verdict}


def test_the_test_reads_each_problem_by_the_picks_tuned_on_the_other_fold_alone() -> None:
    """Each problem's out-of-fold picks detect permute from 1/2 on, so they read equivalent. The
    MLP that each fold tuned on its own problems detects permute from 1/8 on there, and so does
    sbibm's network, which no fold picked. Either would read the MLP better.
    """
    folds = pd.Series([0, 0, 1, 1], index=[f'lme4/{problem}/0' for problem in range(4)])
    picks = {
        '0': {'mlp': 'sbi-fixed-1', 'forest': 'forest'},
        '1': {'mlp': 'scikit_learn-fixed-1', 'forest': 'forest-leaf_5'},
        'all': {'mlp': 'sbi-fixed-1', 'forest': 'forest'},
    }
    candidates = ['sbibm-fixed-1', 'sbi-fixed-1', 'scikit_learn-fixed-1', 'forest', 'forest-leaf_5']
    tables = []
    for problem, fold in folds.items():
        early = ('sbibm-fixed-1', picks[str(fold)]['mlp'])
        for candidate in candidates:
            smallest = 0.125 if candidate in early else 0.5
            tables.append(_tabulate_problem(candidate, problem, 0.5, _detect_from(smallest), 1.0))
    selected = tuning.select_picks(pd.concat(tables), tuning.assign_picks(folds, picks))
    verdicts = tuning.read_test(selected).set_index('subgroup')
    assert verdicts['verdict'].to_dict() == {'all': 'equivalent', 'p_2_5': 'equivalent'}


# the verdicts on the MLP per subgroup and axis, the CPU seconds of each kind in the suite and
# whether they lie within the ceiling, and the default with whether the other kind stays
DEFAULTS = [
    pytest.param(
        [('all', 'permute', 'better'), ('all', 'shrink', 'better'), ('all', 'skew', 'worse')],
        {'mlp': (8.0, True), 'forest': (4.0, True)},
        ('mlp', True),
        id='the MLP wins two axes and the forest one, so the forest stays beside it',
    ),
    pytest.param(
        [('all', 'permute', 'better'), ('all', 'skew', 'worse')],
        {'mlp': (8.0, True), 'forest': (4.0, True)},
        ('forest', True),
        id='each wins one axis, so the cheaper forest is the default',
    ),
    pytest.param(
        [('all', 'permute', 'better'), ('all', 'skew', 'equivalent'), ('p_2_5', 'skew', 'worse')],
        {'mlp': (8.0, True), 'forest': (4.0, True)},
        ('mlp', False),
        id='the forest wins in a bin of p alone, so it drops',
    ),
    pytest.param(
        [('all', 'permute', 'better'), ('all', 'shrink', 'better'), ('all', 'skew', 'worse')],
        {'mlp': (50.0, False), 'forest': (4.0, True)},
        ('forest', False),
        id="the MLP's wins lie beyond the ceiling, so they do not count and it drops",
    ),
]


@pytest.mark.parametrize(('cells', 'speeds', 'choice'), DEFAULTS)
def test_the_default_wins_more_axes_in_the_suite_and_the_other_stays_if_it_wins_any(
    cells: list[tuple[str, str, str]],
    speeds: dict[str, tuple[float, bool]],
    choice: tuple[str, bool],
) -> None:
    verdicts = pd.DataFrame(cells, columns=['subgroup', 'axis', 'verdict'])
    verdicts = verdicts.assign(first='mlp', second='forest')
    rows = []
    for kind, (seconds, within) in speeds.items():
        rows.append({'subgroup': 'all', 'metric': kind, 'seconds': seconds, 'within': within})
    assert tuning.choose_default(verdicts, pd.DataFrame(rows)) == choice
