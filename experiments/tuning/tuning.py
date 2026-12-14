"""tuning.py tunes the two classifiers of the classifier two-sample test (C2ST), the multilayer
perceptron (MLP) and the random forest, and tests them against each other on MixedBench's suite 1.1.

Two folds split the problems by table and stratify them by bin of p. Each fold picks a network
among 20 and a forest among 5 on its own problems, and every problem is read by the other fold's
picks.
Every candidate first scores the three unchanged chain splits of every problem (its nulls), and a
candidate whose 90th percentile of CPU seconds per C2ST exceeds the bound in a bin of p scores no
change. The others score the twelve changes of the forms experiment at 82 sizes, on the same draws
and folds.
A candidate ties with the best of its kind while the bootstrap interval of its deficit, over
tables, includes 0, and the fastest tie is the pick.
The test reads the out-of-fold picks against each other by the rules of the forms experiment and
chooses the default of agreement.c2st. Its arms read the picks on 500 draws per chain, on one SD
changed alone, and by their CPU seconds on 4,000 vs. 4,000 draws.

pipeline:
---------
the parameters of each problem in the forms experiment
-> the folds and the setup, recorded once           draw_folds, lock_setup
a round of a problem: the nulls, a candidate's changes or an arm of the picks
-> the draws, the folds and the seeds of each C2ST  draw_trials
-> its AUCs and CPU seconds per C2ST                score_problem
-> one table of the round                           collect
-> the bound and the projected CPU hours            check_bound
-> the score, the speed and the ties per fold       rank_candidates
-> the fastest tie of each kind, recorded once      pick_candidates, lock_setup
-> each problem's picks from the other fold         assign_picks
-> the rows of each problem's out-of-fold picks     tabulate_out_of_fold
-> the verdicts on the MLP against the forest       read_test
-> the default of agreement.c2st                    choose_default

Run from the repo root: the lock once, then one problem per cluster task and one array per round
(run.sbatch), then the steps that read the tables:

    uv run --group experiments python experiments/tuning/tuning.py lock
    uv run --group experiments python experiments/tuning/tuning.py score --round nulls \\
        --task 17 --references <mixedbench>/references/1.1 --work experiments/tuning/work/v2
    uv run --group experiments python experiments/tuning/tuning.py collect --round nulls \\
        --work experiments/tuning/work/v2
    uv run --group experiments python experiments/tuning/tuning.py bound

The changes take `--candidate <name>`, one array per candidate within the bound, before the picks:

    uv run --group experiments python experiments/tuning/tuning.py pick

The arms (`--round draws`, `timing` and `sparse`) read the recorded picks, before the test:

    uv run --group experiments python experiments/tuning/tuning.py test
    uv run --group experiments python experiments/tuning/tuning.py arms
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import subprocess
import sys
import typing
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from bayesvet import nulls

sys.path.insert(0, str(Path(__file__).parents[1] / 'forms'))  # forms.py is a script

import forms

# =====================================================================================
# the classifiers
# =====================================================================================

Width = Literal['fixed', 'per_parameter']
Schedule = Literal['sbibm', 'scikit_learn', 'sbi', 'bayesflow']

# how each published setup trains: what it stops on, its learning rate and its batch.
# sbibm 1.1.0 (https://github.com/sbi-benchmark/sbibm/blob/v1.1.0/sbibm/metrics/c2st.py) trains
# until the training loss gains less than 1e-4 for 10 epochs, as scikit-learn's defaults do.
# sbi 0.27.0 (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py) and BayesFlow
# 2.1.1 (https://github.com/bayesflow-org/bayesflow/blob/v2.1.1/bayesflow/diagnostics/metrics/
# classifier_two_sample_test.py) stop once the accuracy on held-out training draws stalls
SCHEDULES: dict[Schedule, dict[str, float | int | bool]] = {
    'sbibm': {'max_iter': 10_000, 'learning_rate_init': 1e-3, 'batch_size': 200},
    'scikit_learn': {'max_iter': 200, 'learning_rate_init': 1e-3, 'batch_size': 200},
    'sbi': {
        'early_stopping': True,
        'validation_fraction': 0.1,
        'n_iter_no_change': 50,
        'max_iter': 1_000,
        'learning_rate_init': 1e-3,
        'batch_size': 200,
    },
    'bayesflow': {
        'early_stopping': True,
        'validation_fraction': 0.2,
        'n_iter_no_change': 5,
        'max_iter': 100,
        'learning_rate_init': 5e-4,
        'batch_size': 128,
    },
}


@dataclass(frozen=True)
class Network:
    """An MLP that C2ST trains on the ranks of the draws.
    - width: 100 units per layer (scikit-learn's default) or 10 per parameter (sbibm's and sbi's)
    - layers: the hidden layers
    - schedule: the published setup it trains as
    - learning rate and batch: the schedule's, unless stage 2 changes one
    """

    width: Width
    layers: int
    schedule: Schedule
    learning_rate: float | None = None
    batch: int | None = None

    @property
    def name(self) -> str:
        """Names the network in its seeds and its tables."""
        name = f'{self.schedule}-{self.width}-{self.layers}'
        if self.learning_rate is not None:
            name += f'-rate{self.learning_rate:g}'
        if self.batch is not None:
            name += f'-batch{self.batch}'
        return name

    def build(self, p: int, seed: int) -> MLPClassifier:
        units = 100 if self.width == 'fixed' else 10 * p
        settings = dict(SCHEDULES[self.schedule])
        if self.learning_rate is not None:
            settings['learning_rate_init'] = self.learning_rate
        if self.batch is not None:
            settings['batch_size'] = self.batch
        return MLPClassifier(
            hidden_layer_sizes=(units,) * self.layers,
            activation='relu',
            solver='adam',
            alpha=1e-4,
            random_state=seed,
            **settings,
        )


# the 16 networks that cross the two widths, the two depths and the four schedules
GRID = tuple(
    Network(width, layers, schedule)
    for width, layers, schedule in itertools.product(
        typing.get_args(Width), (1, 2), typing.get_args(Schedule)
    )
)


# the parameters each split of a tree may draw from
Features = Literal['sqrt', 'all']


@dataclass(frozen=True)
class Forest:
    """A random forest that C2ST trains on the ranks of the draws. By default it is scikit-learn's.
    - trees: 100 by default (scikit-learn's)
    - features: the square root of p by default (scikit-learn's and ranger's), or all (bagging)
    - leaf: the fewest draws in a leaf, 1 by default (scikit-learn's and ranger's for classification)
    """

    trees: int = 100
    features: Features = 'sqrt'
    leaf: int = 1

    @property
    def name(self) -> str:
        """Names the forest in its seeds and its tables by the settings it changes."""
        name = 'forest'
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value != field.default:
                name += f'-{field.name}_{value}'
        return name

    def build(self, p: int, seed: int) -> ClassifierMixin:
        features = None if self.features == 'all' else 'sqrt'
        return RandomForestClassifier(
            n_estimators=self.trees,
            max_features=features,
            min_samples_leaf=self.leaf,
            random_state=seed,
        )


Classifier = Network | Forest

# the two kinds of classifier, each with its own pick
Kind = Literal['mlp', 'forest']

# the candidates: the grid, four changes of scikit-learn's default network to its learning rate or
# its batch, and five forests. The forests change scikit-learn's to published defaults: ranger's
# 500 trees (Wright & Ziegler, 2017), every parameter at each split as bagging draws them
# (Breiman, 1996), and leaves of at least 5 draws, as ranger and randomForest (Liaw & Wiener, 2002)
# grow them for regression
CANDIDATES: tuple[Classifier, ...] = (
    *GRID,
    Network('fixed', 1, 'scikit_learn', learning_rate=5e-4),
    Network('fixed', 1, 'scikit_learn', learning_rate=3e-3),
    Network('fixed', 1, 'scikit_learn', batch=64),
    Network('fixed', 1, 'scikit_learn', batch=512),
    Forest(),
    Forest(trees=500),
    Forest(features='all'),
    Forest(leaf=5),
    Forest(trees=500, leaf=5),
)

# =====================================================================================
# the study
# =====================================================================================

# the rounds of a problem's tasks: the nulls of every candidate, the changes of one candidate, and
# the arms of the picks
Round = Literal['nulls', 'changes', 'draws', 'timing', 'sparse']

# the prefix of every seed, so no candidate meets the noise the first tuning picked on
PREFIX = 'retune'

# the sizes that the extension of forms v4 added to its grid (scores.parquet), so the run scores
# them from the start
EXTENSION: dict[forms.Axis, tuple[float, ...]] = {
    'shift': (0.00625,),
    'inflate': (1.00625,),
    'deflate': (1.00625,),
    'heavier': (0.03125,),
    'lighter': (0.03125, 4.0),
    'skew': (0.015625,),
    'permute': (0.015625,),
    'shrink': (0.015625,),
    'stuck': (0.0025,),
}

# the sizes of each axis: forms' grid and its extension
SIZES: dict[forms.Axis, tuple[float, ...]] = {}
for axis, grid in forms.SIZES.items():
    SIZES[axis] = grid + EXTENSION.get(axis, ())

# the changes of the sparse arm, each made to one SD alone: the eight marginal changes, permute and
# shrink
SPARSE_AXES: tuple[forms.Axis, ...] = (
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
)

# the draws per chain of the draw-count arm, half of the suite's 1,000
DRAWS = 500

# the draws per chain of the timing arm, so each half of a chain split holds 4,000
NORMAL_DRAWS = 2_000

# the setup of the study and the picks, each recorded once, the table of each round (ignored by
# git), and the rows of each problem's out-of-fold picks in every round (tracked)
DIR = Path(__file__).parent
SETUP = DIR / 'setup.json'
PICKS = DIR / 'picks.json'
OUT_OF_FOLD = DIR / 'out_of_fold.parquet'
TABLES: dict[Round, Path] = {
    'nulls': DIR / 'nulls.parquet',
    'changes': DIR / 'changes.parquet',
    'draws': DIR / 'draws.parquet',
    'timing': DIR / 'timing.parquet',
    'sparse': DIR / 'sparse.parquet',
}

# the CPU seconds per C2ST that a candidate may take at the 90th percentile of every bin of p
BOUND = 180.0

# the threads of a C2ST. More threads mostly spin between the small matrix products of a network,
# and its CPU seconds would count the spinning
THREADS = 1

# the C2STs of a candidate's changes on a problem: each size of each axis on each of three splits
CHANGES = 3 * sum(len(sizes) for sizes in SIZES.values())

# the problems the study drops for every candidate, so all are compared on the same problems: on
# the suite's largest (p 198) the changes of the four per-parameter networks with two layers would
# outlast the run (#22)
DROPPED = ('github_sigrist2023/data/airbnb.csv.gz/1',)

# =====================================================================================
# the classifiers by name
# =====================================================================================


def find_classifier(name: str) -> Classifier:
    for candidate in CANDIDATES:
        if candidate.name == name:
            return candidate
    raise ValueError(f'no candidate is named {name}')


def find_kind(name: str) -> Kind:
    return 'mlp' if isinstance(find_classifier(name), Network) else 'forest'


# =====================================================================================
# the folds and the setup lock
# =====================================================================================


def draw_folds(p: pd.Series) -> pd.Series:
    """Draws the fold of each problem, 0 or 1, grouped by table and stratified by bin of p, from the
    parameters of each problem.
    """
    seed = int(forms.seed_generator(f'{PREFIX}/folds').integers(2**32))
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    bins = forms.bin_problems(p)
    tables = forms.name_tables(p.index)
    folds = pd.Series(0, index=p.index, name='fold')
    for fold, (_, held_out) in enumerate(splitter.split(p, bins, groups=tables)):
        folds.iloc[held_out] = fold
    return folds  # (n,)


def describe_setup(folds: pd.Series) -> dict:
    """Describes the setup of the study: the folds, the candidates, the sizes, the arms and the
    rules that read them.
    """
    return {
        'folds': folds.to_dict(),
        'prefix': PREFIX,
        'candidates': [candidate.name for candidate in CANDIDATES],
        'schedules': SCHEDULES,
        'sizes': SIZES,
        'arms': {'draws': DRAWS, 'normal_draws': NORMAL_DRAWS, 'sparse': SPARSE_AXES},
        'p_bins': forms.P_BINS,
        'bound': BOUND,
        'threads': THREADS,
        'margin': forms.MARGIN,
        'ceiling': forms.CEILING,
        'resamples': forms.RESAMPLES,
    }


def lock_setup(setup: dict, path: Path) -> str:
    """Records the setup at the first run and refuses a later run whose setup differs. Returns the
    hash of the setup, which every table of a run carries.
    """
    text = json.dumps(setup, indent=2, sort_keys=True)
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError(f'the setup differs from {path}, so it starts a new study')
    return hashlib.sha256(text.encode()).hexdigest()


def lock_study() -> tuple[pd.Series, str]:
    """Reads the fold of each problem and refuses a setup other than the recorded one. Returns the
    folds, whose order numbers the tasks, and the hash of the setup.
    """
    # only the lock step writes the setup, so a task fails without it
    folds = pd.Series(json.loads(SETUP.read_text())['folds'], name='fold')
    return folds, lock_setup(describe_setup(folds), SETUP)


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def draw_column(parameters: list[str], problem: str) -> int:
    """Draws the column of one SD of the problem, a random effect's or the residual one."""
    sds = []
    for column, name in enumerate(parameters):
        if forms.classify_parameter(name) == 'sd':
            sds.append(column)
    rng = forms.seed_generator(f'{PREFIX}/{problem}/column')
    return int(rng.choice(sds))


def perturb_column(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    axis: forms.Axis,
    size: float,
    column: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Changes one column of the candidate draws by one size of the axis, and leaves the others."""
    changed = candidate.copy()  # (s, p)
    single = forms.perturb(
        candidate[:, [column]], reference[:, [column]], axis, size, rng
    )  # (s, 1)
    changed[:, [column]] = single
    return changed  # (s, p)


@dataclass(frozen=True)
class Trial:
    """One C2ST of a round: its changed candidate draws, its reference draws and its folds, all
    seeded from its key without the classifier, so every classifier scores the same draws on the
    same folds.
    - labels: the problem, p, the round, the axis, the size, the split and, in the sparse arm, the
      changed column
    """

    labels: dict[str, str | int | float]
    key: str
    candidate: np.ndarray  # (s, p)
    reference: np.ndarray  # (s', p)
    folds: StratifiedKFold

    def build(self, classifier: Classifier) -> ClassifierMixin:
        """Builds the classifier, seeded from the key and its name."""
        p = self.candidate.shape[1]
        seed = int(forms.seed_generator(f'{self.key}/{classifier.name}').integers(2**32))
        return classifier.build(p, seed)


def draw_trials(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    problem: str,
    round: Round,
) -> Iterator[Trial]:
    """Draws the C2STs of one round of the problem. A null's size is NaN."""
    match round:
        case 'nulls':
            yield from _draw_splits(chains, problem, round, ['null'])
        case 'changes':
            yield from _draw_splits(chains, problem, round, list(SIZES))
        case 'draws':
            # the first draws of each chain, so the chain splits and their nulls stay as they are
            first = chains[:, :DRAWS]  # (4, DRAWS, p)
            yield from _draw_splits(first, problem, round, ['null', *SIZES])
        case 'timing':
            normal = _draw_normal(chains, problem)  # (4, NORMAL_DRAWS, p)
            yield from _draw_splits(normal, problem, round, ['null'])
        case 'sparse':
            column = draw_column(parameters, problem)
            labels = {'column': parameters[column]}
            yield from _draw_splits(chains, problem, round, SPARSE_AXES, column, labels)


def _draw_splits(
    chains: np.ndarray,  # (4, s, p)
    problem: str,
    round: Round,
    axes: Sequence[forms.AxisOrNull],
    column: int | None = None,
    labels: dict[str, str] | None = None,
) -> Iterator[Trial]:
    """Draws each size of each axis on each of the three chain splits, with every column changed or
    the given one alone.
    """
    p = chains.shape[2]
    splits = nulls.split_chains(chains)
    for axis in axes:
        sizes = (math.nan,) if axis == 'null' else SIZES[axis]
        for size in sizes:
            for split, (candidate, reference) in enumerate(splits):
                key = f'{PREFIX}/{problem}/{round}/{axis}/{size}/{split}'
                rng = forms.seed_generator(key)
                if axis == 'null':
                    changed = candidate  # (2s, p)
                elif column is None:
                    changed = forms.perturb(candidate, reference, axis, size, rng)  # (2s, p)
                else:
                    changed = perturb_column(candidate, reference, axis, size, column, rng)
                seed = int(rng.integers(2**32))
                folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                cells = {
                    'problem': problem,
                    'p': p,
                    'round': round,
                    'axis': axis,
                    'size': size,
                    'split': split,
                    **(labels or {}),
                }
                yield Trial(cells, key, changed, reference, folds)


def score_problem(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    problem: str,
    round: Round,
    classifiers: Sequence[Classifier],
) -> pd.DataFrame:
    """Scores one round of the problem by each classifier, one row per C2ST with its AUC and CPU
    seconds.
    """
    rows = []
    for trial in draw_trials(chains, parameters, problem, round):
        for classifier in classifiers:
            auc, seconds = _run_c2st(classifier, trial)
            rows.append(
                {**trial.labels, 'classifier': classifier.name, 'auc': auc, 'cpu_seconds': seconds}
            )
    return pd.DataFrame(rows)


def _run_c2st(classifier: Classifier, trial: Trial) -> tuple[float, float]:
    """Runs C2ST with the classifier and returns its AUC and its CPU seconds."""
    model = trial.build(classifier)
    # both halves hold two chains, so the MLP needs no weights to weigh them alike
    with threadpool_limits(limits=THREADS):
        auc, _, seconds = forms.score_c2st(model, trial.candidate, trial.reference, trial.folds)
    return auc, seconds


def _draw_normal(
    chains: np.ndarray,  # (4, s, p)
    problem: str,
) -> np.ndarray:
    """Draws four chains from a normal with the mean and the covariance of the problem's draws."""
    p = chains.shape[2]
    draws = chains.reshape(-1, p)  # (4s, p)
    mean = draws.mean(axis=0)  # (p,)
    covariance = np.cov(draws, rowvar=False)  # (p, p)
    rng = forms.seed_generator(f'{PREFIX}/{problem}/normal')
    return rng.multivariate_normal(mean, covariance, size=(4, NORMAL_DRAWS))  # (4, NORMAL_DRAWS, p)


# =====================================================================================
# a task on the cluster
# =====================================================================================


def score_task(
    references: Path,
    round: Round,
    task: int,
    candidate: str | None,
    work: Path,
) -> None:
    """Scores one round of one problem and writes its table into the round's directory, or into the
    candidate's within it for the changes. The task refuses to run under a setup other than the
    recorded one.
    """
    folds, key = lock_study()
    problem = folds.index[task]
    chains, parameters = forms.read_chains(references, problem)
    match round:
        case 'nulls':
            classifiers = CANDIDATES
            directory = work / round
        case 'changes':
            classifiers = (find_classifier(candidate),)
            directory = work / round / candidate
        case 'draws' | 'timing' | 'sparse':
            # the picks are recorded once, so every task of an arm reads the same ones
            picks = assign_picks(folds, json.loads(PICKS.read_text())).loc[problem]
            classifiers = [find_classifier(name) for name in picks]
            directory = work / round
    table = score_problem(chains, parameters, problem, round, classifiers)
    table['setup'] = key
    table['commit'] = read_commit()
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / f'{task}.parquet')


def read_commit() -> str:
    command = ['git', 'rev-parse', 'HEAD']
    done = subprocess.run(command, capture_output=True, check=True, text=True)
    return done.stdout.strip()


# =====================================================================================
# the table of a round
# =====================================================================================


def collect(work: Path, folds: pd.Series) -> pd.DataFrame:
    """Joins the tables of every task in the work directory of a round but the dropped problems',
    and fails on a missing task or on tables of two setups.
    """
    # the changes keep a directory per candidate, and the other rounds keep their tables in their own
    directories = sorted(work.glob('*/'))
    if not directories:
        directories = [work]
    # the folds' order numbers the tasks, the dropped problems' included
    tasks = [task for task, problem in enumerate(folds.index) if problem not in DROPPED]
    paths = []
    for directory in directories:
        paths += [directory / f'{task}.parquet' for task in tasks]
    # Lustre opens small files slowly, so many threads read them at once
    with ThreadPoolExecutor(max_workers=32) as pool:
        tables = list(pool.map(pd.read_parquet, paths))
    table = pd.concat(tables, ignore_index=True)
    setups = table['setup'].unique()
    if len(setups) > 1:
        raise ValueError(f'the tables of {work} come from {len(setups)} setups')
    return table


# =====================================================================================
# the bound and the picks
# =====================================================================================


def check_bound(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the 90th percentile of the CPU seconds of the null C2STs of each classifier per bin
    of p, whether it lies within the bound, and the CPU hours its changes would take, each C2ST at
    the mean of its problem's nulls.
    """
    null = table[table['axis'] == 'null']
    keys = ['classifier', forms.bin_problems(null['p']).rename('bin')]
    bound = null.groupby(keys)['cpu_seconds'].quantile(0.9).rename('seconds').to_frame()
    bound['within'] = bound['seconds'] <= BOUND
    means = null.groupby([*keys, 'problem'])['cpu_seconds'].mean()
    bound['hours'] = means.groupby(level=['classifier', 'bin']).sum() * CHANGES / 3600
    return bound.reset_index()


def rank_candidates(table: pd.DataFrame) -> pd.DataFrame:
    """Ranks the candidates by their score and their speed, and tells which tie with the best of
    their kind within the bound. The score is the share of the sizes a candidate detects (in points), averaged
    over the sizes of each axis, then over the axes, then over the problems of each bin of p and then
    over the bins. The speed is the median CPU seconds per C2ST in each bin, averaged over the bins.
    A candidate ties with the best of its kind while the 95% bootstrap interval of its deficit
    includes 0.
    """
    shares = _detect_changes(table)  # (n, classifiers)
    p = table.groupby('problem')['p'].first()
    bins = forms.bin_problems(p)[shares.index]  # (n,)
    scores = shares.groupby(bins).mean().mean()  # (classifiers,)
    within = check_bound(table).groupby('classifier')['within'].all()
    kinds = scores.index.to_series().map(find_kind)  # (classifiers,)
    eligible = within[scores.index]
    best = scores[eligible].groupby(kinds[eligible]).idxmax()  # (kinds,)
    # the best of each candidate's kind
    rivals = kinds.map(best)  # (classifiers,)
    low, high = _bootstrap_deficits(shares, bins, rivals)
    medians = table.groupby(['classifier', forms.bin_problems(table['p'])])['cpu_seconds'].median()
    ranking = pd.DataFrame(
        {
            'kind': kinds,
            'score': scores,
            'speed': medians.groupby(level='classifier').mean(),
            'within': within,
            'deficit': scores[rivals].to_numpy() - scores,
            'low': low,
            'high': high,
        }
    )
    ranking['tied'] = ranking['within'] & (ranking['low'] <= 0) & (ranking['high'] >= 0)
    return ranking.rename_axis('classifier').reset_index()


def _detect_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the share of the sizes (in points) that each classifier detects on each problem,
    averaged over the sizes of each axis and then over the axes.
    """
    cells = _detect_sizes(table)
    axes = cells.groupby(['problem', 'classifier', 'axis'])['detected'].mean()
    shares = axes.groupby(['problem', 'classifier']).mean()
    return shares.unstack('classifier')  # (n, classifiers)


def _detect_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Tells whether each classifier detects each size of each axis on each problem (in points, so
    0 or 100). A classifier detects a size once its AUC, averaged over the three chain splits,
    exceeds the largest of its own three null AUCs.
    """
    keys = ['classifier', 'problem']
    null = table[table['axis'] == 'null'].groupby(keys)['auc'].max().rename('null')
    perturbed = table[table['axis'] != 'null']
    means = perturbed.groupby([*keys, 'p', 'axis', 'size'])['auc'].mean()
    cells = means.reset_index().join(null, on=keys)
    cells['detected'] = 100.0 * (cells['auc'] > cells['null'])
    return cells


def _bootstrap_deficits(
    shares: pd.DataFrame,  # (n, classifiers)
    bins: pd.Series,  # (n,)
    rivals: pd.Series,  # (classifiers,)
) -> tuple[pd.Series, pd.Series]:
    """Computes the 95% percentile bootstrap interval of the deficit of each classifier to its rival
    (i.e. the best of its kind).
    Each resample draws the tables of all problems, and each bin of p averages the problems it
    drew, so the weight of a problem within its bin changes from resample to resample.
    """
    rng = forms.seed_generator(f'{PREFIX}/deficits')
    weights = forms.resample_tables(shares.index, rng)  # (resamples, n)
    labels = bins.unique()
    scores = np.zeros((forms.RESAMPLES, shares.shape[1]))  # (resamples, classifiers)
    for label in labels:
        drawn = weights[:, (bins == label).to_numpy()]  # (resamples, problems of the bin)
        block = shares[bins == label].to_numpy()  # (problems of the bin, classifiers)
        means = drawn @ block / drawn.sum(axis=1, keepdims=True)  # (resamples, classifiers)
        scores += means / len(labels)
    columns = shares.columns.get_indexer(rivals[shares.columns])  # (classifiers,)
    deficits = scores[:, columns] - scores  # (resamples, classifiers)
    low, high = np.percentile(deficits, [2.5, 97.5], axis=0)  # (classifiers,) each
    return pd.Series(low, index=shares.columns), pd.Series(high, index=shares.columns)


def pick_candidates(ranking: pd.DataFrame) -> dict[Kind, str]:
    """Picks the fastest candidate of each kind among the ties with the best of its kind."""
    tied = ranking[ranking['tied']]
    fastest = tied.groupby('kind')['speed'].idxmin()
    return tied.loc[fastest].set_index('kind')['classifier'].to_dict()


def assign_picks(folds: pd.Series, picks: dict[str, dict[Kind, str]]) -> pd.DataFrame:
    """Gives each problem the pick of each kind tuned on the other fold, so no pick reads a
    problem it was tuned on.
    """
    # the picks are keyed by the fold they were tuned on, as JSON keys them
    others = [picks[str(1 - fold)] for fold in folds]
    return pd.DataFrame(others, index=folds.index)  # (n, kinds)


# =====================================================================================
# the test
# =====================================================================================


def select_picks(table: pd.DataFrame, assigned: pd.DataFrame) -> pd.DataFrame:
    """Keeps each problem's rows of its picks, each named by its kind, so the MLP and the forest
    read alike across folds whose picks differ. The pick's name moves to its own column.
    """
    picks = assigned.rename_axis('problem').reset_index()
    picks = picks.melt(id_vars='problem', var_name='kind', value_name='classifier')
    selected = table.merge(picks, on=['problem', 'classifier'], validate='many_to_one')
    return selected.rename(columns={'classifier': 'pick', 'kind': 'classifier'})


def tabulate_shares(table: pd.DataFrame) -> pd.DataFrame:
    """Lays out the detections of each classifier as the forms experiment's shares, in the suite
    and in the bin of p of each problem.
    """
    cells = _label_subgroups(_detect_sizes(table))
    shares = cells.rename(columns={'classifier': 'metric', 'detected': 'share'})
    return shares[['problem', 'subgroup', 'axis', 'size', 'metric', 'share']]


def _label_subgroups(table: pd.DataFrame) -> pd.DataFrame:
    """Repeats each row of a table once for the suite and once for the bin of p of its problem."""
    suite = table.assign(subgroup='all')
    bins = table.assign(subgroup=forms.bin_problems(table['p']))
    return pd.concat([suite, bins], ignore_index=True)


def read_test(table: pd.DataFrame) -> pd.DataFrame:
    """Reads the verdict on the MLP against the forest per subgroup (the suite and each bin of p)
    and axis, by the rules of the forms experiment, on every size the run scored.
    """
    shares = tabulate_shares(table)
    # the bootstrap is seeded from the pair, so its intervals reproduce
    cells = forms.compare_cells(shares, 'mlp', 'forest', forms.seed_generator(f'{PREFIX}/test'))
    verdicts = cells.groupby(['subgroup', 'axis'])['verdict'].agg(list).map(forms.read_axis)
    return verdicts.reset_index().assign(first='mlp', second='forest')


def compare_speeds(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the median CPU seconds per C2ST of each classifier per subgroup, and whether it
    lies within the forms experiment's ceiling of the cheapest.
    """
    fits = _label_subgroups(table)
    medians = fits.groupby(['subgroup', 'classifier'])['cpu_seconds'].median()
    cheapest = medians.groupby(level='subgroup').transform('min')
    speeds = medians.rename('seconds').to_frame()
    speeds['within'] = medians <= forms.CEILING * cheapest
    return speeds.rename_axis(['subgroup', 'metric']).reset_index()


def tabulate_out_of_fold(folds: pd.Series, picks: dict[str, dict[Kind, str]]) -> pd.DataFrame:
    """Joins the rows of each problem's out-of-fold picks in every round, each named by its kind."""
    tables = []
    for path in TABLES.values():
        tables.append(pd.read_parquet(path))
    return select_picks(pd.concat(tables, ignore_index=True), assign_picks(folds, picks))


def choose_default(verdicts: pd.DataFrame, speeds: pd.DataFrame) -> tuple[Kind, bool]:
    """Chooses the default classifier of agreement.c2st: the kind that wins more axes in the suite,
    or the cheaper one at a tie. Returns it and whether the other kind stays as an argument, which
    it does if it wins some axis in the suite too. A win counts as forms.list_wins counts it.
    """
    wins = forms.list_wins(verdicts, speeds)
    suite = wins.loc[wins['subgroup'] == 'all', 'method']
    counts = suite.value_counts().reindex(typing.get_args(Kind), fill_value=0)  # (kinds,)
    seconds = speeds[speeds['subgroup'] == 'all'].set_index('metric')['seconds']  # (kinds,)
    if counts['mlp'] == counts['forest']:
        default = seconds.idxmin()
    else:
        default = counts.idxmax()
    other = counts.drop(default).iloc[0]
    return default, bool(other > 0)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description="The tuning and test of C2ST's classifiers.")
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('lock', help='draws the folds and records the setup')
    score = steps.add_parser('score', help='scores one round of one problem')
    score.add_argument('--references', type=Path, required=True,
                       help="the suite's reference directory")
    score.add_argument('--task', type=int, required=True, help="the problem's index in the folds")
    score.add_argument('--candidate', help="the name of the candidate whose changes a task scores")
    gather = steps.add_parser('collect', help="joins the tasks' tables into <round>.parquet")
    for step in (score, gather):
        step.add_argument('--round', choices=typing.get_args(Round), required=True,
                          help='the nulls, the changes of one candidate or an arm')
        step.add_argument('--work', type=Path, required=True, help="the tasks' tables")
    steps.add_parser('bound', help='prints the bound, the candidates within it and their CPU hours')
    steps.add_parser('pick', help='prints the ranking per fold and on all problems, records the picks')
    steps.add_parser('test', help='writes the out-of-fold table, prints the verdicts and the default')
    steps.add_parser('arms', help="prints the arms' verdicts and the timing")
    # fmt: on
    args = parser.parse_args()
    match args.step:
        case 'lock':
            scores = pd.read_parquet(forms.SCORES, columns=['problem', 'parameter'])
            folds = draw_folds(forms.count_parameters(scores))
            lock_setup(describe_setup(folds), SETUP)
        case 'score':
            if (args.round == 'changes') != (args.candidate is not None):
                score.error('the changes, and only they, take a candidate')
            score_task(args.references, args.round, args.task, args.candidate, args.work)
        case 'collect':
            folds, _ = lock_study()
            collect(args.work / args.round, folds).to_parquet(TABLES[args.round])
        case 'bound':
            bound = check_bound(pd.read_parquet(TABLES['nulls']))
            print(bound.to_string())
            within = bound.groupby('classifier')['within'].all()
            hours = bound.groupby('classifier')['hours'].sum()
            print('within:', *within.index[within])
            print(f'changes: {hours[within].sum():.0f} CPU hours')
        case 'pick':
            folds, _ = lock_study()
            tables = [pd.read_parquet(TABLES['nulls']), pd.read_parquet(TABLES['changes'])]
            table = pd.concat(tables, ignore_index=True)
            # each fold picks on its own problems, and the release takes the pick on all of them
            halves = {
                '0': folds.index[folds == 0],
                '1': folds.index[folds == 1],
                'all': folds.index,
            }
            picks = {}
            for name, problems in halves.items():
                ranking = rank_candidates(table[table['problem'].isin(problems)])
                # the bound decided on every problem which candidates score their changes
                scored = ranking['score'].notna()
                if not ranking.loc[scored, 'within'].all():
                    raise ValueError(
                        f'a candidate that scored its changes lies beyond the bound '
                        f'on the problems of {name}'
                    )
                print(f'problems: {name}')
                print(ranking.to_string())
                picks[name] = pick_candidates(ranking)
            lock_setup(picks, PICKS)
            print(json.dumps(picks, indent=2))
        case 'test':
            folds, _ = lock_study()
            table = tabulate_out_of_fold(folds, json.loads(PICKS.read_text()))
            table.to_parquet(OUT_OF_FOLD)
            main = table[table['round'].isin(['nulls', 'changes'])]
            verdicts = read_test(main)
            speeds = compare_speeds(main)
            print(verdicts.pivot(index='axis', columns='subgroup', values='verdict').to_string())
            print(speeds.to_string())
            default, both = choose_default(verdicts, speeds)
            print(f'default: {default}, both stay: {both}')
        case 'arms':
            table = pd.read_parquet(OUT_OF_FOLD)
            # the draw-count arm brings its own nulls, and the sparse arm reads the main run's
            arms = {'draws': ['draws'], 'sparse': ['nulls', 'sparse']}
            for arm, rounds in arms.items():
                verdicts = read_test(table[table['round'].isin(rounds)])
                print(f'arm: {arm}')
                print(
                    verdicts.pivot(index='axis', columns='subgroup', values='verdict').to_string()
                )
            print(compare_speeds(table[table['round'] == 'timing']).to_string())
