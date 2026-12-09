"""tuning.py tunes the multilayer perceptron (MLP) of the classifier two-sample test (C2ST) on
80% of MixedBench's suite 1.1 and tests it against the random forest on the other 20%.

Stage 1 crosses two widths, two depths and four published training schedules into 16 networks,
and stage 2 changes the learning rate or the batch of its pick.
Each network first scores the three unchanged chain splits of every problem (its nulls).
A network whose 90th percentile of CPU seconds per C2ST exceeds the bound in a bin of p scores no
perturbation, except sbibm's network, the baseline.
The others score the joint axes of the forms experiment, on the same draws and folds, and the pick
is the fastest network whose deficit to the best stays within 5 points.
The pilot tunes the forest too. On 70 problems of each bin of p of the tuning, it scores
scikit-learn's forest and three changes of it alone on the joint axes, then the changes that beat
the default combined, and picks the fastest forest that ties with the best, as for the networks.
The test scores both picks on all twelve axes and reads their verdict by the rules of the forms
experiment, recommending the faster one where they are equivalent.

pipeline:
---------
the parameters of each problem in the forms experiment
-> the split and the setup, recorded once            draw_split, lock_setup
a classifier, a problem and an axis (or the null)
-> its AUCs and CPU seconds per size and split       score_problem
-> one table of a part                               collect
-> the bound and the projected CPU hours             check_bound
-> the score, the speed and the ties                 rank_networks
-> the fastest of the ties                           pick_network
-> the networks of stage 2                           probe
-> the pilot's problems and setup, recorded once     draw_pilot, lock_setup
-> the forest of the pilot's stage 2                 combine_changes
-> the forest that agreement.c2st keeps              pick_network
-> the test's verdicts and recommendations           read_test
-> the MLP that agreement.c2st keeps                 choose_mlp

Run from the repo root: the lock once, then one problem per cluster task and one array per
classifier and axis (run.sbatch), then the steps that read the tables:

    uv run --group experiments python experiments/tuning/tuning.py lock
    uv run --group experiments python experiments/tuning/tuning.py score --part tuning \\
        --task 17 --classifier sbibm-per_parameter-2 --axis null \\
        --references <mixedbench>/references/1.1 --work experiments/tuning/work
    uv run --group experiments python experiments/tuning/tuning.py collect --part tuning \\
        --work experiments/tuning/work
    uv run --group experiments python experiments/tuning/tuning.py bound
    uv run --group experiments python experiments/tuning/tuning.py rank
    uv run --group experiments python experiments/tuning/tuning.py extend
    uv run --group experiments python experiments/tuning/tuning.py test

An extension of the test adds `--size <size>` to the task of its axis.
The pilot scores and collects its forests as `--part pilot`, then prints its ranking and pick:

    uv run --group experiments python experiments/tuning/tuning.py pilot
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
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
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


# the 16 networks of stage 1, crossing the two widths, the two depths and the four schedules
GRID = tuple(
    Network(width, layers, schedule)
    for width, layers, schedule in itertools.product(
        typing.get_args(Width), (1, 2), typing.get_args(Schedule)
    )
)

# stage 2 changes the learning rate of its pick to the two of these it lacks, or its batch to
# either of these
PROBED_RATES = (5e-4, 1e-3, 3e-3)
PROBED_BATCHES = (64, 512)


# the parameters each split of a tree may draw from
Features = Literal['sqrt', 'all']


@dataclass(frozen=True)
class Forest:
    """A random forest that C2ST trains on the ranks of the draws. By default it is scikit-learn's,
    which the test pits against the tuned network.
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


# the pilot's change to each setting of the default forest, each a published default:
# ranger's 500 trees (Wright & Ziegler, 2017), every parameter at each split as bagging draws them
# (Breiman, 1996), and leaves of at least 5 draws, as ranger and randomForest (Liaw & Wiener, 2002)
# grow them for regression
CHANGES: dict[str, int | str] = {'trees': 500, 'features': 'all', 'leaf': 5}


def combine_forest(fields: Iterable[str]) -> Forest:
    """Builds the forest that makes the pilot's changes to the named settings of the default."""
    return Forest(**{field: CHANGES[field] for field in fields})


# stage 1 of the pilot: the default forest and each change alone
PILOT_FORESTS = (Forest(), *[combine_forest([field]) for field in CHANGES])


Classifier = Network | Forest

# =====================================================================================
# the study
# =====================================================================================

# the tuning picks the network on its part of the problems, and the test reads it on the rest.
# The pilot reads the forests on some of the tuning's problems
Part = Literal['tuning', 'test', 'pilot']

# the share of each bin of p that the tuning reads
TUNING_SHARE = 0.8

# the problems the pilot draws from each bin of p of the tuning's. The score weighs the bins alike,
# and the bin of p 16-198 holds 86 of the tuning's problems
PILOT_PROBLEMS = 70

# the setup of the study, recorded at its first run, and the table of each part
DIR = Path(__file__).parent
SETUP = DIR / 'setup.json'
PILOT = DIR / 'pilot.json'
TABLES: dict[Part, Path] = {
    'tuning': DIR / 'tuning.parquet',
    'test': DIR / 'test.parquet',
    'pilot': DIR / 'pilot.parquet',
}

# the CPU seconds per C2ST that a network may take at the 90th percentile of every bin of p
BOUND = 180.0

# the threads of a C2ST. More threads mostly spin between the small matrix products of a network,
# and its CPU seconds would count the spinning
THREADS = 1

# the C2STs of a problem in the tuning: each size of the joint axes on each of three chain splits
PERTURBATIONS = 3 * sum(len(forms.SIZES[axis]) for axis in forms.JOINT_AXES)

# =====================================================================================
# the classifiers by name
# =====================================================================================


def probe(pick: Network) -> tuple[Network, ...]:
    """Lists the networks of stage 2, each of which changes the learning rate or the batch of the
    pick of stage 1.
    """
    own = SCHEDULES[pick.schedule]['learning_rate_init']
    probes = []
    for rate in PROBED_RATES:
        if rate != own:
            probes.append(dataclasses.replace(pick, learning_rate=rate))
    for batch in PROBED_BATCHES:
        probes.append(dataclasses.replace(pick, batch=batch))
    return tuple(probes)


def find_classifier(name: str) -> Classifier:
    """Finds the classifier of the name among the grid, every probe of stage 2 and every forest
    that makes some of the pilot's changes.
    """
    candidates = list(GRID)
    for network in GRID:
        candidates += probe(network)
    for size in range(len(CHANGES) + 1):
        for fields in itertools.combinations(CHANGES, size):
            candidates.append(combine_forest(fields))
    for candidate in candidates:
        if candidate.name == name:
            return candidate
    raise ValueError(f'no classifier is named {name}')


# =====================================================================================
# the split and the setup lock
# =====================================================================================


def draw_split(p: pd.Series) -> dict[Part, list[str]]:
    """Draws the problems of the tuning from each bin of p, from the parameters of each problem.
    Each part keeps the order of the suite.
    """
    rng = forms.seed_generator('tuning/split')
    drawn = p.groupby(forms.bin_problems(p)).sample(frac=TUNING_SHARE, random_state=rng)
    tuned = p.index.isin(drawn.index)
    return {'tuning': p.index[tuned].tolist(), 'test': p.index[~tuned].tolist()}


def draw_pilot(p: pd.Series) -> list[str]:
    """Draws the pilot's problems from each bin of p, from the parameters of each of the tuning's
    problems. The pilot keeps the order of the suite.
    """
    rng = forms.seed_generator('tuning/pilot')
    drawn = p.groupby(forms.bin_problems(p)).sample(n=PILOT_PROBLEMS, random_state=rng)
    return p.index[p.index.isin(drawn.index)].tolist()


def describe_setup(split: dict[Part, list[str]]) -> dict:
    """Describes the setup of the study: the split, the classifiers and the rules that read them."""
    return {
        'split': split,
        'grid': [network.name for network in GRID],
        'schedules': SCHEDULES,
        'probes': {'rates': PROBED_RATES, 'batches': PROBED_BATCHES},
        'sizes': forms.SIZES,
        'caps': forms.CAPS,
        'p_bins': forms.P_BINS,
        'bound': BOUND,
        'threads': THREADS,
        'margin': forms.MARGIN,
        'resamples': forms.RESAMPLES,
    }


def describe_pilot(problems: list[str]) -> dict:
    """Describes the setup of the pilot: its problems, its forests and the rules that read them."""
    return {
        'problems': problems,
        'forests': [forest.name for forest in PILOT_FORESTS],
        'changes': CHANGES,
        'sizes': forms.SIZES,
        'caps': forms.CAPS,
        'p_bins': forms.P_BINS,
        'bound': BOUND,
        'threads': THREADS,
        'margin': forms.MARGIN,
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


def lock_part(part: Part) -> tuple[list[str], str]:
    """Reads the problems of the part and refuses a setup other than the recorded one of its study.
    Returns the problems and the hash of the setup.
    """
    # the setups come from their files, so a task fails without them, and only the lock step writes
    # them
    split = json.loads(SETUP.read_text())['split']
    key = lock_setup(describe_setup(split), SETUP)
    if part != 'pilot':
        return split[part], key
    problems = json.loads(PILOT.read_text())['problems']
    return problems, lock_setup(describe_pilot(problems), PILOT)


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def score_problem(
    chains: np.ndarray,  # (4, s, p)
    problem: str,
    classifier: Classifier,
    axis: forms.AxisOrNull,
    sizes: Sequence[float],
) -> pd.DataFrame:
    """Scores each size of the axis on each of the three chain splits by the AUC of C2ST, with its
    CPU seconds. The null has no size, which its rows give as NaN.
    """
    p = chains.shape[2]
    splits = nulls.split_chains(chains)
    rows = []
    for size in sizes:
        for split, (candidate, reference) in enumerate(splits):
            # the draws and the folds are seeded without the classifier, so every classifier
            # scores the same draws on the same folds
            key = f'{problem}/{axis}/{size}/{split}'
            rng = forms.seed_generator(key)
            if axis != 'null':
                candidate = forms.perturb(candidate, reference, axis, size, rng)  # (2s, p)
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
            seed = int(forms.seed_generator(f'{key}/{classifier.name}').integers(2**32))
            model = classifier.build(p, seed)
            # both halves hold two chains, so the MLP needs no weights to weigh them alike
            with threadpool_limits(limits=THREADS):
                auc, _, seconds = forms.score_c2st(model, candidate, reference, folds)
            rows.append(
                {
                    'problem': problem,
                    'p': p,
                    'classifier': classifier.name,
                    'axis': axis,
                    'size': size,
                    'split': split,
                    'auc': auc,
                    'cpu_seconds': seconds,
                }
            )
    return pd.DataFrame(rows)


# =====================================================================================
# a task on the cluster
# =====================================================================================


def score_task(
    references: Path,
    part: Part,
    task: int,
    classifier: Classifier,
    axis: forms.AxisOrNull,
    size: float | None,
    work: Path,
) -> None:
    """Scores one problem of the part by the classifier on the grid of the axis, on one size of
    its extension or on the null, and writes the table into the directory of the axis.
    The task refuses to run under a setup other than the recorded one.
    """
    problems, key = lock_part(part)
    problem = problems[task]
    chains, _ = forms.read_chains(references, problem)
    if axis == 'null':
        sizes = (math.nan,)
        name = f'{task}.parquet'
    elif size is None:
        sizes = forms.SIZES[axis]
        name = f'{task}.parquet'
    else:
        sizes = (size,)
        name = f'{task}-{size}.parquet'
    table = score_problem(chains, problem, classifier, axis, sizes)
    table['setup'] = key
    table['commit'] = _read_commit()
    directory = work / part / classifier.name / axis
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / name)


def _read_commit() -> str:
    command = ['git', 'rev-parse', 'HEAD']
    done = subprocess.run(command, capture_output=True, check=True, text=True)
    return done.stdout.strip()


# =====================================================================================
# the table of a part
# =====================================================================================


def collect(work: Path, tasks: int) -> pd.DataFrame:
    """Joins the tables of every classifier and axis in the work directory of a part, extensions
    included, and fails on a missing task or on tables of two setups.
    """
    paths = []
    for directory in sorted(work.glob('*/*/')):
        paths += [directory / f'{task}.parquet' for task in range(tasks)]
        paths += sorted(directory.glob('*-*.parquet'))
    # Lustre opens small files slowly, so many threads read them at once
    with ThreadPoolExecutor(max_workers=32) as pool:
        tables = list(pool.map(pd.read_parquet, paths))
    table = pd.concat(tables, ignore_index=True)
    setups = table['setup'].unique()
    if len(setups) > 1:
        raise ValueError(f'the tables of {work} come from {len(setups)} setups')
    return table


# =====================================================================================
# the bound and the pick
# =====================================================================================


def check_bound(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the 90th percentile of the CPU seconds of the null C2STs of each classifier per bin
    of p, whether it lies within the bound, and the CPU hours its perturbations would take, each
    C2ST at the mean of its problem's nulls.
    """
    null = table[table['axis'] == 'null']
    keys = ['classifier', forms.bin_problems(null['p']).rename('bin')]
    bound = null.groupby(keys)['cpu_seconds'].quantile(0.9).rename('seconds').to_frame()
    bound['within'] = bound['seconds'] <= BOUND
    means = null.groupby([*keys, 'problem'])['cpu_seconds'].mean()
    bound['hours'] = means.groupby(level=['classifier', 'bin']).sum() * PERTURBATIONS / 3600
    return bound.reset_index()


def rank_networks(table: pd.DataFrame) -> pd.DataFrame:
    """Ranks the classifiers by their score and their speed, and tells which tie with the best
    within the bound. The score is the share of the sizes of the joint axes a classifier detects (in
    points), averaged over the problems of each bin of p and then over the bins. The speed is the
    median CPU seconds per C2ST in each bin, averaged over the bins.
    A classifier ties while the 95% bootstrap interval of its deficit to the best stays within the
    margin of the forms experiment.
    """
    shares = _detect_changes(table)  # (n, classifiers)
    p = table.groupby('problem')['p'].first()
    bins = forms.bin_problems(p)[shares.index]  # (n,)
    scores = shares.groupby(bins).mean().mean()
    within = check_bound(table).groupby('classifier')['within'].all()
    best = scores[within[scores.index]].idxmax()
    low, high = _bootstrap_deficits(shares, bins, best)
    medians = table.groupby(['classifier', forms.bin_problems(table['p'])])['cpu_seconds'].median()
    ranking = pd.DataFrame(
        {
            'score': scores,
            'speed': medians.groupby(level='classifier').mean(),
            'within': within,
            'deficit': scores[best] - scores,
            'low': low,
            'high': high,
        }
    )
    ranking['tied'] = ranking['within'] & (ranking['high'] < forms.MARGIN)
    return ranking.rename_axis('classifier').reset_index()


def _detect_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the share of the sizes of the joint axes (in points) that each classifier detects on
    each problem.
    """
    cells = _detect_sizes(table)
    joint = cells[cells['axis'].isin(forms.JOINT_AXES)]
    shares = joint.groupby(['problem', 'classifier'])['detected'].mean()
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
    best: str,
) -> tuple[pd.Series, pd.Series]:
    """Computes the 95% percentile bootstrap interval of the deficit of each classifier to the best,
    with the problems resampled within each bin of p.
    """
    rng = forms.seed_generator('tuning/deficits')
    groups = shares.groupby(bins)
    scores = np.zeros((forms.RESAMPLES, shares.shape[1]))  # (resamples, classifiers)
    for _, block in groups:
        n = len(block)
        # each resample counts how often it draws each problem of the bin
        counts = rng.multinomial(n, np.full(n, 1 / n), size=forms.RESAMPLES)  # (resamples, n)
        scores += counts @ block.to_numpy() / n / groups.ngroups
    deficits = scores[:, [shares.columns.get_loc(best)]] - scores  # (resamples, classifiers)
    low, high = np.percentile(deficits, [2.5, 97.5], axis=0)  # (classifiers,) each
    return pd.Series(low, index=shares.columns), pd.Series(high, index=shares.columns)


def pick_network(ranking: pd.DataFrame) -> str:
    tied = ranking[ranking['tied']]
    return tied.loc[tied['speed'].idxmin(), 'classifier']


def _read_pick(part: Part) -> str:
    """Reads the pick off the table of the tuning or the pilot."""
    return pick_network(rank_networks(pd.read_parquet(TABLES[part])))


# =====================================================================================
# the test
# =====================================================================================


def read_test(table: pd.DataFrame, pick: str, forest: str) -> pd.DataFrame:
    """Reads the verdict on the pick against the forest per subgroup (the suite and each bin of p)
    and axis, by the rules of the forms experiment, and the classifier it recommends there.
    """
    # the table keeps the default forest the test read before the pilot, which must not set the
    # ceiling or serve where the pair detect alike
    table = table[table['classifier'].isin([pick, forest])]
    _, verdicts = forms.read_pair(_tabulate_shares(table), pick, forest)
    speeds = _compare_speeds(table)
    wins = forms.list_wins(verdicts, speeds)
    test = verdicts[['subgroup', 'axis', 'verdict']].merge(
        wins[['subgroup', 'axis', 'method']], how='left', on=['subgroup', 'axis']
    )
    # where the two detect alike, the faster one serves
    seconds = speeds.pivot(index='subgroup', columns='metric', values='seconds')
    equivalent = test['verdict'] == 'equivalent'
    test.loc[equivalent, 'method'] = test.loc[equivalent, 'subgroup'].map(seconds.idxmin(axis=1))
    return test.rename(columns={'method': 'recommended'})


def _tabulate_shares(table: pd.DataFrame) -> pd.DataFrame:
    """Lays out the detections of each classifier as the forms experiment's shares, in the suite
    and in the bin of p of each problem.
    """
    cells = _label_subgroups(_detect_sizes(table))
    shares = cells.rename(columns={'classifier': 'metric', 'detected': 'share'})
    return shares[['problem', 'subgroup', 'axis', 'size', 'metric', 'share']]


def _compare_speeds(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the median CPU seconds per C2ST of each classifier per subgroup, and whether it
    lies within the forms experiment's ceiling of the cheapest.
    """
    fits = _label_subgroups(table)
    medians = fits.groupby(['subgroup', 'classifier'])['cpu_seconds'].median()
    cheapest = medians.groupby(level='subgroup').transform('min')
    speeds = medians.rename('seconds').to_frame()
    speeds['within'] = medians <= forms.CEILING * cheapest
    return speeds.rename_axis(['subgroup', 'metric']).reset_index()


def _label_subgroups(table: pd.DataFrame) -> pd.DataFrame:
    """Repeats each row of a table once for the suite and once for the bin of p of its problem."""
    suite = table.assign(subgroup='all')
    bins = table.assign(subgroup=forms.bin_problems(table['p']))
    return pd.concat([suite, bins], ignore_index=True)


def choose_mlp(test: pd.DataFrame, pick: str) -> str:
    """Chooses the MLP of agreement.c2st: the pick if the test recommends it for being better than
    the forest somewhere, else sbibm's network as the costly alternative.
    """
    wins = test[(test['verdict'] == 'better') & (test['recommended'] == pick)]
    return pick if len(wins) else "sbibm's network (the fallback)"


# =====================================================================================
# the pilot
# =====================================================================================


def combine_changes(ranking: pd.DataFrame) -> Forest | None:
    """Combines the changes whose forests score above the default in the pilot's stage 1, if two
    or more do, since stage 1 scored each alone.
    """
    scores = ranking.set_index('classifier')['score']
    helpful = []
    for field in CHANGES:
        if scores[combine_forest([field]).name] > scores[Forest().name]:
            helpful.append(field)
    if len(helpful) < 2:
        return None
    return combine_forest(helpful)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description='The tuning of the MLP of C2ST over suite 1.1.')
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('lock', help="draws the split and the pilot's problems and records the setups")
    score = steps.add_parser('score', help='scores one problem by one classifier on one axis')
    score.add_argument('--references', type=Path, required=True,
                       help="the suite's reference directory")
    score.add_argument('--task', type=int, required=True, help="the problem's index in its part")
    score.add_argument('--classifier', required=True, help="a network's or a forest's name")
    score.add_argument('--axis', choices=typing.get_args(forms.AxisOrNull), required=True,
                       help='the axis a task scores, or null for the unchanged splits')
    score.add_argument('--size', type=float, help="one size of the axis's extension")
    gather = steps.add_parser('collect', help="joins the tasks' tables into <part>.parquet")
    for step in (score, gather):
        step.add_argument('--part', choices=typing.get_args(Part), required=True,
                          help='the problems of the tuning or of the test')
        step.add_argument('--work', type=Path, required=True, help="the tasks' tables")
    steps.add_parser('bound', help="prints the tuning's bound and projected CPU hours")
    steps.add_parser('rank', help="prints the tuning's ranking, its pick and the pick's probes")
    steps.add_parser('extend', help="prints the sizes the test's pair adds to the grid")
    steps.add_parser('test', help="prints the test's verdicts, speeds and the MLP it keeps")
    steps.add_parser('pilot', help="prints the pilot's ranking, its stage 2 and its pick")
    # fmt: on
    args = parser.parse_args()
    match args.step:
        case 'lock':
            scores = pd.read_parquet(forms.SCORES, columns=['problem', 'parameter'])
            p = forms.count_parameters(scores)
            split = draw_split(p)
            lock_setup(describe_setup(split), SETUP)
            lock_setup(describe_pilot(draw_pilot(p[split['tuning']])), PILOT)
        case 'score':
            if args.axis == 'null' and args.size is not None:
                score.error('the null takes no size')
            classifier = find_classifier(args.classifier)
            score_task(
                args.references, args.part, args.task, classifier, args.axis, args.size, args.work
            )
        case 'collect':
            problems, _ = lock_part(args.part)
            collect(args.work / args.part, len(problems)).to_parquet(TABLES[args.part])
        case 'bound':
            print(check_bound(pd.read_parquet(TABLES['tuning'])).to_string())
        case 'rank':
            ranking = rank_networks(pd.read_parquet(TABLES['tuning']))
            pick = pick_network(ranking)
            print(ranking.to_string())
            print(f'pick: {pick}')
            print('probes:', *[network.name for network in probe(find_classifier(pick))])
        case 'extend':
            pick = _read_pick('tuning')
            forest = _read_pick('pilot')
            shares = _tabulate_shares(pd.read_parquet(TABLES['test']))
            for axis, size in forms.extend_axes(forms.average_shares(shares), pick, forest):
                print(axis, size)
        case 'test':
            pick = _read_pick('tuning')
            forest = _read_pick('pilot')
            table = pd.read_parquet(TABLES['test'])
            test = read_test(table, pick, forest)
            print(test.to_string())
            print(_compare_speeds(table).to_string())
            print(f'mlp: {choose_mlp(test, pick)}')
        case 'pilot':
            ranking = rank_networks(pd.read_parquet(TABLES['pilot']))
            print(ranking.to_string())
            combination = combine_changes(ranking)
            if combination is None:
                print('stage 2: none, since fewer than two changes beat the default')
            else:
                print(f'stage 2: {combination.name}')
            print(f'pick: {pick_network(ranking)}')
