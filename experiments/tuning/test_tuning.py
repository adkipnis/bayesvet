"""Tests the seams of the tuning: the networks, the split and the setup lock, the scoring of a
problem, the table of a part, the bound and the pick. Run by hand from the repo root:

    uv run --group experiments pytest experiments/tuning
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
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


def _read_steps(network: MLPClassifier) -> tuple[float, int]:
    return network.learning_rate_init, network.batch_size


def _read_rest(network: MLPClassifier) -> dict[str, object]:
    """Every setting of the network but its learning rate and its batch."""
    settings = network.get_params()
    del settings['learning_rate_init'], settings['batch_size']
    return settings


# stage 2 tries the two learning rates of 5e-4, 1e-3 and 3e-3 that its pick lacks, and batches of
# 64 and 512, each beside the pick's other one
PROBES = [
    pytest.param(
        'sbibm', {(5e-4, 200), (3e-3, 200), (1e-3, 64), (1e-3, 512)}, id='sbibm, at 1e-3 and 200'
    ),
    pytest.param(
        'bayesflow',
        {(1e-3, 128), (3e-3, 128), (5e-4, 64), (5e-4, 512)},
        id='bayesflow, at 5e-4 and 128',
    ),
]


@pytest.mark.parametrize(('schedule', 'steps'), PROBES)
def test_stage_2_changes_the_picks_learning_rate_or_its_batch_alone(
    schedule: tuning.Schedule, steps: set[tuple[float, int]]
) -> None:
    pick = tuning.Network('per_parameter', 2, schedule)
    probes = tuning.probe(pick)
    built = [network.build(p=3, seed=0) for network in probes]
    kept = _read_rest(pick.build(p=3, seed=0))
    assert {_read_steps(network) for network in built} == steps
    assert all(_read_rest(network) == kept for network in built)
    names = {network.name for network in probes}
    assert len(names) == 4
    assert not names & {network.name for network in tuning.GRID}


# =====================================================================================
# the split and the setup lock
# =====================================================================================


def _twenty_problems() -> pd.Series:
    """The parameters of 20 problems: 10 in the bin of p 2-5, 5 in p 6-15 and 5 in p 16-198."""
    p = [3] * 10 + [10] * 5 + [20] * 5
    return pd.Series(p, index=[f'problem {index}' for index in range(20)])


def test_the_split_draws_80_percent_of_each_bin_for_the_tuning() -> None:
    p = _twenty_problems()
    split = tuning.draw_split(p)
    tuned = p[split['tuning']]
    assert tuned.value_counts().to_dict() == {3: 8, 10: 4, 20: 4}
    assert sorted(split['tuning'] + split['test']) == sorted(p.index)


def test_the_split_is_the_same_on_every_draw() -> None:
    """The split is fixed before the first run, so the lock can refuse a changed one."""
    assert tuning.draw_split(_twenty_problems()) == tuning.draw_split(_twenty_problems())


def test_the_lock_records_the_setup_at_the_first_run_and_passes_it_later(tmp_path: Path) -> None:
    path = tmp_path / 'setup.json'
    first = tuning.lock_setup({'sizes': (0.25, 0.5)}, path)
    later = tuning.lock_setup({'sizes': (0.25, 0.5)}, path)
    assert path.exists()
    assert first == later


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


# a small network that stops early, so it trains in a moment
SMALL = tuning.Network('fixed', 1, 'bayesflow')


def test_a_rerun_of_a_problem_reproduces_every_auc() -> None:
    """A preempted task reruns, and its table must not change."""
    first = tuning.score_problem(_draw_chains(), 'a', SMALL, 'permute', (0.5,))
    rerun = tuning.score_problem(_draw_chains(), 'a', SMALL, 'permute', (0.5,))
    assert first['auc'].tolist() == rerun['auc'].tolist()


# the null scores each chain split once, and an axis each of its sizes on each split
ROWS = [
    pytest.param('null', (math.nan,), 3, id='the null'),
    pytest.param('permute', (0.25, 0.5), 6, id='two sizes of permute'),
]


@pytest.mark.parametrize(('axis', 'sizes', 'rows'), ROWS)
def test_a_problem_scores_each_size_on_each_split_with_its_cpu_seconds(
    axis: str, sizes: tuple[float, ...], rows: int
) -> None:
    table = tuning.score_problem(_draw_chains(), 'a', tuning.Forest(), axis, sizes)
    assert len(table) == rows
    assert set(table['split']) == {0, 1, 2}
    assert table[['auc', 'cpu_seconds']].gt(0).all(axis=None)


# =====================================================================================
# the table of a part
# =====================================================================================


def _write_work(work: Path, setups: tuple[str, str] = ('x', 'x')) -> None:
    """Writes the null and permute tables of two networks on two problems, and an extension of
    permute for problem 0. The tables of problem 1 carry the second setup.
    """
    for classifier in ('one', 'two'):
        for axis in ('null', 'permute'):
            directory = work / classifier / axis
            directory.mkdir(parents=True)
            for task, setup in enumerate(setups):
                table = pd.DataFrame({'problem': [task], 'auc': [0.5], 'setup': [setup]})
                table.to_parquet(directory / f'{task}.parquet')
    extension = pd.DataFrame({'problem': [0], 'auc': [0.5], 'setup': [setups[0]]})
    extension.to_parquet(work / 'two' / 'permute' / '0-2.0.parquet')


def test_collect_joins_every_task_of_every_classifier_and_axis_with_the_extension(
    tmp_path: Path,
) -> None:
    _write_work(tmp_path)
    assert len(tuning.collect(tmp_path, tasks=2)) == 2 * 2 * 2 + 1


def test_collect_fails_on_a_missing_task(tmp_path: Path) -> None:
    _write_work(tmp_path)
    (tmp_path / 'one' / 'permute' / '1.parquet').unlink()
    with pytest.raises(FileNotFoundError, match='permute'):
        tuning.collect(tmp_path, tasks=2)


def test_collect_fails_on_tables_of_two_setups(tmp_path: Path) -> None:
    """Results are compared only under one setup."""
    _write_work(tmp_path, setups=('x', 'y'))
    with pytest.raises(ValueError, match='setups'):
        tuning.collect(tmp_path, tasks=2)


# =====================================================================================
# the bound and the pick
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


def test_a_network_lies_within_the_bound_up_to_180_seconds_at_the_90th_percentile() -> None:
    """The 90th percentile of 0, 10, ..., 200 is 180. The perturbations project from each problem's
    mean null: 54 C2STs of a problem at 1/3 of its three nulls' seconds, so 2,100 seconds of nulls
    project 2,100 * 18 / 3,600 = 10.5 hours, and 2,121 seconds 10.605 hours.
    """
    table = pd.concat([_tabulate_null_seconds('a', 0.0), _tabulate_null_seconds('b', 1.0)])
    bound = tuning.check_bound(table).set_index('classifier')
    assert bound['bin'].tolist() == ['p_2_5', 'p_2_5']
    assert bound['seconds'].to_dict() == pytest.approx({'a': 180.0, 'b': 181.0})
    assert bound['within'].to_dict() == {'a': True, 'b': False}
    assert bound['hours'].to_dict() == pytest.approx({'a': 10.5, 'b': 10.605})


def _tabulate_problem(
    classifier: str, problem: int, p: int, null: float, auc: float, seconds: float
) -> pd.DataFrame:
    """Three null C2STs of a problem at one AUC and three of permute at another, each taking the
    same CPU seconds.
    """
    return pd.DataFrame(
        {
            'classifier': classifier,
            'problem': f'problem {problem}',
            'p': p,
            'axis': ['null'] * 3 + ['permute'] * 3,
            'size': [math.nan] * 3 + [0.5] * 3,
            'split': [0, 1, 2] * 2,
            'auc': [null] * 3 + [auc] * 3,
            'cpu_seconds': seconds,
        }
    )


def test_a_network_scores_its_detections_over_its_own_nulls_with_every_bin_weighed_alike() -> None:
    """Both networks score permute at an AUC of 0.6 on every problem. Network a detects it on the
    three problems of p 3, whose nulls lie below, and on none of p 10: its score is 50, not 75.
    Network b's nulls lie above on every problem, so it detects nothing. Network a's median CPU
    seconds are 2 in the bin of p 2-5 and 10 in the bin of p 6-15, so its speed is 6.
    """
    tables = [
        _tabulate_problem('a', 0, 3, null=0.5, auc=0.6, seconds=1.0),
        _tabulate_problem('a', 1, 3, null=0.5, auc=0.6, seconds=2.0),
        _tabulate_problem('a', 2, 3, null=0.5, auc=0.6, seconds=9.0),
        _tabulate_problem('a', 3, 10, null=0.7, auc=0.6, seconds=10.0),
    ]
    for problem, p in enumerate((3, 3, 3, 10)):
        tables.append(_tabulate_problem('b', problem, p, null=0.65, auc=0.6, seconds=1.0))
    ranking = tuning.rank_networks(pd.concat(tables)).set_index('classifier')
    assert ranking['score'].to_dict() == {'a': 50.0, 'b': 0.0}
    assert ranking.loc['a', 'speed'] == 6.0


def _tabulate_network(classifier: str, missed: int, seconds: list[float]) -> pd.DataFrame:
    """A network on 40 problems of p 3 that detects permute on all but the first `missed`, taking
    the given CPU seconds per C2ST on each problem.
    """
    tables = []
    for problem in range(40):
        auc = 0.5 if problem < missed else 0.6
        tables.append(
            _tabulate_problem(classifier, problem, 3, null=0.55, auc=auc, seconds=seconds[problem])
        )
    return pd.concat(tables)


def test_the_pick_is_the_fastest_network_within_the_bound_that_ties_with_the_best() -> None:
    """Networks best and equal detect permute on all 40 problems, at 100 and 50 CPU seconds.
    Network uncertain misses one problem at 1 second, a deficit of 2.5 points whose interval
    reaches 7.5, since a resample draws that problem 3 times with a chance of 8%. Network outside
    detects every problem at a median of 10 seconds, but its 90th percentile of 500 lies beyond the
    bound.
    """
    tables = [
        _tabulate_network('best', 0, [100.0] * 40),
        _tabulate_network('equal', 0, [50.0] * 40),
        _tabulate_network('uncertain', 1, [1.0] * 40),
        _tabulate_network('outside', 0, [10.0] * 30 + [500.0] * 10),
    ]
    assert tuning.pick_network(tuning.rank_networks(pd.concat(tables))) == 'equal'


# =====================================================================================
# the test
# =====================================================================================


def _tabulate_permute(
    classifier: str, problem: int, null: float, smallest: float, seconds: float
) -> pd.DataFrame:
    """Three null C2STs of a problem of p 3 at one AUC, and the six sizes of permute on three
    splits each, at an AUC of 0.6 from the smallest size on and of 0.5 below it. Every C2ST takes
    the same CPU seconds.
    """
    sizes = forms.SIZES['permute']
    aucs = [0.6 if size >= smallest else 0.5 for size in sizes]
    return pd.DataFrame(
        {
            'classifier': classifier,
            'problem': f'problem {problem}',
            'p': 3,
            'axis': ['null'] * 3 + ['permute'] * 18,
            'size': [math.nan] * 3 + [size for size in sizes for _ in range(3)],
            'split': [0, 1, 2] * 7,
            'auc': [null] * 3 + [auc for auc in aucs for _ in range(3)],
            'cpu_seconds': seconds,
        }
    )


def _read_permute(table: pd.DataFrame, pick: str) -> pd.DataFrame:
    """The test's rows of permute, by subgroup."""
    test = tuning.read_test(table, pick)
    return test[test['axis'] == 'permute'].set_index('subgroup')


def test_the_pick_reads_better_where_it_detects_what_the_forest_misses_and_is_recommended() -> None:
    """On four problems, the pick detects permute from 1/8 on and the forest from 1/2 on, so the
    pick leads by 100 points at 1/8 and 1/4 and ties elsewhere. Every problem lies in the bin of
    p 2-5, which reads as the suite does.
    """
    tables = []
    for problem in range(4):
        tables += [
            _tabulate_permute('pick', problem, null=0.5, smallest=0.125, seconds=8.0),
            _tabulate_permute('forest', problem, null=0.5, smallest=0.5, seconds=5.0),
        ]
    permute = _read_permute(pd.concat(tables), 'pick')
    assert permute['verdict'].to_dict() == {'all': 'better', 'p_2_5': 'better'}
    assert permute['recommended'].to_dict() == {'all': 'pick', 'p_2_5': 'pick'}


def test_where_both_detect_alike_the_faster_classifier_is_recommended() -> None:
    """Both detect permute from 1/8 on, so they read equivalent, and the pick runs faster."""
    tables = []
    for problem in range(4):
        tables += [
            _tabulate_permute('pick', problem, null=0.5, smallest=0.125, seconds=1.0),
            _tabulate_permute('forest', problem, null=0.5, smallest=0.125, seconds=5.0),
        ]
    permute = _read_permute(pd.concat(tables), 'pick')
    assert permute['verdict'].to_dict() == {'all': 'equivalent', 'p_2_5': 'equivalent'}
    assert permute['recommended'].to_dict() == {'all': 'pick', 'p_2_5': 'pick'}


def test_each_classifier_detects_over_its_own_nulls() -> None:
    """Both score permute at 0.6 from 1/8 on, but the forest's nulls lie at 0.65, above every AUC
    it reaches, so the forest detects nothing and the pick reads better.
    """
    tables = []
    for problem in range(4):
        tables += [
            _tabulate_permute('pick', problem, null=0.5, smallest=0.125, seconds=8.0),
            _tabulate_permute('forest', problem, null=0.65, smallest=0.125, seconds=5.0),
        ]
    permute = _read_permute(pd.concat(tables), 'pick')
    assert permute['verdict'].to_dict() == {'all': 'better', 'p_2_5': 'better'}
