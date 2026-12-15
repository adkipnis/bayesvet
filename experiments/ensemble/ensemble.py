"""ensemble.py tests an ensemble of the two classifiers of the classifier two-sample test (C2ST),
the random forest and the multilayer perceptron (MLP), against each of them on MixedBench's suite
1.1.

The ensemble averages the probabilities of the tuning's forest and MLP (a soft vote), so C2ST
scores one AUC, which the existing nulls calibrate.
The run meets the tuning's draws, folds and seeds. In each fold it fits the forest and the MLP
once and reads three AUCs off their probabilities: the forest's, the MLP's and the ensemble's.
The verdicts read the ensemble against each member by the rules of the tuning's test, and decide
whether agreement.c2st takes it as its default, as an option or not at all.

pipeline:
---------
the tuning's folds, setup and picks
-> the run's setup, recorded once                       lock_run
a round of a problem: the main round or an arm
-> three AUCs and CPU seconds per C2ST                  score_problem, score_trial
-> one table of every round                             tuning.collect
-> the rows and detections that moved since the tuning  check_pairing
-> the verdicts on the ensemble against each member     read_verdicts
-> default, option or dropped                           read_outcome

Run from the repo root: the lock once, then one problem per cluster task and one array per round
(run.sbatch), then the steps that read the table:

    uv run --group experiments python experiments/ensemble/ensemble.py lock
    uv run --group experiments python experiments/ensemble/ensemble.py score --round main \\
        --task 17 --references <mixedbench>/references/1.1 --work experiments/ensemble/work
    uv run --group experiments python experiments/ensemble/ensemble.py collect \\
        --work experiments/ensemble/work
    uv run --group experiments python experiments/ensemble/ensemble.py test
    uv run --group experiments python experiments/ensemble/ensemble.py arms
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import typing
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

# tuning.py and forms.py are scripts
sys.path.insert(0, str(Path(__file__).parents[1] / 'tuning'))
sys.path.insert(0, str(Path(__file__).parents[1] / 'forms'))

import forms
import tuning

# =====================================================================================
# the study
# =====================================================================================

# the rounds of a problem's tasks, one array each: the main round scores the tuning's nulls and
# changes in one task, and each arm its own round of the tuning
Round = Literal['main', 'draws', 'timing', 'sparse']
ROUNDS: dict[Round, tuple[tuning.Round, ...]] = {
    'main': ('nulls', 'changes'),
    'draws': ('draws',),
    'timing': ('timing',),
    'sparse': ('sparse',),
}

# the pairs the verdicts read, each the ensemble against one of its members
PAIRS = (('ensemble', 'forest'), ('ensemble', 'mlp'))

# the setup of the run, recorded once, and the rows of every round (tracked)
DIR = Path(__file__).parent
SETUP = DIR / 'setup.json'
SCORES = DIR / 'scores.parquet'

# =====================================================================================
# the setup lock
# =====================================================================================


def describe_setup(key: str, picks: dict[str, dict[tuning.Kind, str]]) -> dict:
    """Describes the setup of the run: the hash of the tuning's setup (its folds, sizes, arms and
    rules), the tuning's picks as the members, the vote, the rounds and the pairs the verdicts read.
    """
    return {
        'tuning': key,
        'picks': picks,
        'voting': 'soft, with equal weights',
        'rounds': ROUNDS,
        'threads': tuning.THREADS,
        'pairs': PAIRS,
    }


def lock_run() -> tuple[pd.Series, str]:
    """Reads the fold of each problem and refuses a setup of the tuning or of the run other than
    the recorded one. Returns the folds, whose order numbers the tasks, and the hash of the run's
    setup.
    """
    folds, key = tuning.lock_study()
    # only the lock step writes the setup, so a task fails without it
    if not SETUP.exists():
        raise FileNotFoundError(f'{SETUP} is not recorded, so the lock step runs first')
    picks = json.loads(tuning.PICKS.read_text())
    return folds, tuning.lock_setup(describe_setup(key, picks), SETUP)


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def score_trial(
    members: dict[tuning.Kind, tuning.Classifier],
    trial: tuning.Trial,
) -> list[dict[str, str | int | float]]:
    """Scores one C2ST by the forest, the MLP and their ensemble, from one fit of each member per
    fold. Returns a row per classifier with its AUC and CPU seconds, the ensemble's the sum of its
    members'.
    """
    features, labels = forms.rank_draws(trial.candidate, trial.reference)
    aucs = {'forest': [], 'mlp': [], 'ensemble': []}
    seconds = {'forest': 0.0, 'mlp': 0.0}
    with threadpool_limits(limits=tuning.THREADS):
        for train, test in trial.folds.split(features, labels):
            probabilities = {}
            for kind, member in members.items():
                model = trial.build(member)
                # CPU time adds up all threads, as forms.score_c2st counts it
                start = time.process_time()
                model.fit(features[train], labels[train])
                probabilities[kind] = model.predict_proba(features[test])[:, 1]  # (test,)
                seconds[kind] += time.process_time() - start
            # the soft vote with equal weights, as VotingClassifier averages the probabilities
            probabilities['ensemble'] = (probabilities['forest'] + probabilities['mlp']) / 2
            for kind, scores in probabilities.items():
                aucs[kind].append(roc_auc_score(labels[test], scores))
    seconds['ensemble'] = seconds['forest'] + seconds['mlp']
    rows = []
    for kind, folds in aucs.items():
        auc = float(np.mean(folds))
        rows.append({**trial.labels, 'classifier': kind, 'auc': auc, 'cpu_seconds': seconds[kind]})
    return rows


def score_problem(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    problem: str,
    round: Round,
    members: dict[tuning.Kind, tuning.Classifier],
) -> pd.DataFrame:
    """Scores one round of the problem by the forest, the MLP and their ensemble, three rows per
    C2ST. A row keeps the tuning's round, so it pairs with the tuning's row of the same C2ST.
    """
    rows = []
    for name in ROUNDS[round]:
        for trial in tuning.draw_trials(chains, parameters, problem, name):
            rows += score_trial(members, trial)
    return pd.DataFrame(rows)


# =====================================================================================
# a task on the cluster
# =====================================================================================


def score_task(references: Path, round: Round, task: int, work: Path) -> None:
    """Scores one round of one problem and writes its table into the round's directory. The task
    refuses to run under a setup of the tuning or of the run other than the recorded one.
    """
    folds, key = lock_run()
    problem = folds.index[task]
    chains, parameters = forms.read_chains(references, problem)
    # the members are the picks tuned on the problem's other fold
    picks = tuning.assign_picks(folds, json.loads(tuning.PICKS.read_text())).loc[problem]
    members = {
        'forest': tuning.find_classifier(picks['forest']),
        'mlp': tuning.find_classifier(picks['mlp']),
    }
    table = score_problem(chains, parameters, problem, round, members)
    table['setup'] = key
    table['commit'] = tuning.read_commit()
    directory = work / round
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / f'{task}.parquet')


# =====================================================================================
# the pairing check
# =====================================================================================

# the columns that name a C2ST, in the run and in the tuning
KEYS = ['problem', 'classifier', 'round', 'axis', 'size', 'split']


def check_pairing(table: pd.DataFrame, out_of_fold: pd.DataFrame) -> pd.DataFrame:
    """Counts per member the rows whose AUC differs from the tuning's row of the same C2ST, and
    the detections in the suite that flip with them, each beside the count of all. A fit may move
    with the node it runs on, so the check fails on neither.
    """
    members = table[table['classifier'] != 'ensemble']
    tuned = out_of_fold[[*KEYS, 'auc']].rename(columns={'auc': 'tuned'})
    # a row the tuning lacks pairs with NaN, so it counts as one that differs
    paired = members.merge(tuned, on=KEYS, how='left', validate='one_to_one')
    run = tuning.tabulate_shares(paired)
    before = tuning.tabulate_shares(paired.assign(auc=paired['tuned']))
    cells = ['problem', 'subgroup', 'axis', 'size', 'metric']
    detections = run.merge(before, on=cells, suffixes=('', '_tuned'), validate='one_to_one')
    detections = detections[detections['subgroup'] == 'all']
    flipped = detections['share'] != detections['share_tuned']
    pairing = pd.DataFrame(
        {
            'rows': paired.groupby('classifier').size(),
            'differ': (paired['auc'] != paired['tuned']).groupby(paired['classifier']).sum(),
            'detections': detections.groupby('metric').size(),
            'flipped': flipped.groupby(detections['metric']).sum(),
        }
    )
    return pairing.rename_axis('classifier')


# =====================================================================================
# the verdicts
# =====================================================================================


def read_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """Reads the verdict on the ensemble against each member per subgroup (the suite and each bin
    of p) and axis, by the rules of the forms experiment.
    """
    shares = tuning.tabulate_shares(table)
    tables = []
    for first, second in PAIRS:
        # the bootstrap of each pair is seeded from its names, so its intervals reproduce
        rng = forms.seed_generator(f'ensemble/{first}/{second}')
        cells = forms.compare_cells(shares, first, second, rng)
        verdicts = cells.groupby(['subgroup', 'axis'])['verdict'].agg(list).map(forms.read_axis)
        tables.append(verdicts.reset_index().assign(first=first, second=second))
    return pd.concat(tables, ignore_index=True)


def show_verdicts(verdicts: pd.DataFrame) -> None:
    """Prints the verdicts of each pair as a table of axes by subgroups."""
    for second, block in verdicts.groupby('second'):
        print(f'the ensemble vs. the {second}')
        print(block.pivot(index='axis', columns='subgroup', values='verdict').to_string())


# =====================================================================================
# the outcome
# =====================================================================================

# what agreement.c2st does with the ensemble: take it as its default, offer it as an option, or
# drop it
Outcome = Literal['default', 'option', 'dropped']


def read_outcome(verdicts: pd.DataFrame, speeds: pd.DataFrame) -> Outcome:
    """Reads the outcome off the verdicts on the ensemble against each member. The ensemble is the
    default if it wins more axes in the suite against the forest than the forest wins against it,
    else an option if it beats both members on some axis in the suite, else dropped. A win counts
    as forms.list_wins counts it.
    """
    wins = forms.list_wins(verdicts, speeds)
    suite = wins[wins['subgroup'] == 'all']
    ahead = ((suite['method'] == 'ensemble') & (suite['rival'] == 'forest')).sum()
    behind = ((suite['method'] == 'forest') & (suite['rival'] == 'ensemble')).sum()
    # at a tie the forest stays the default
    if ahead > behind:
        return 'default'
    best = forms.list_best(verdicts, speeds)
    if ((best['method'] == 'ensemble') & (best['subgroup'] == 'all')).any():
        return 'option'
    return 'dropped'


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description="The ensemble of C2ST's classifiers vs. each.")
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('lock', help='records the setup')
    score = steps.add_parser('score', help='scores one round of one problem')
    score.add_argument('--references', type=Path, required=True,
                       help="the suite's reference directory")
    score.add_argument('--task', type=int, required=True, help="the problem's index in the folds")
    score.add_argument('--round', choices=typing.get_args(Round), required=True,
                       help='the main round or an arm')
    gather = steps.add_parser('collect', help="joins the tasks' tables into scores.parquet")
    for step in (score, gather):
        step.add_argument('--work', type=Path, required=True,
                          help="the tasks' tables, one directory per round")
    steps.add_parser('test', help='prints the verdicts, the speeds, the pairing and the outcome')
    steps.add_parser('arms', help="prints the arms' verdicts and pairing, and the timing")
    # fmt: on
    args = parser.parse_args()
    match args.step:
        case 'lock':
            _, key = tuning.lock_study()
            tuning.lock_setup(describe_setup(key, json.loads(tuning.PICKS.read_text())), SETUP)
        case 'score':
            score_task(args.references, args.round, args.task, args.work)
        case 'collect':
            folds, _ = lock_run()
            tuning.collect(args.work, folds).to_parquet(SCORES)
        case 'test':
            table = pd.read_parquet(SCORES)
            main = table[table['round'].isin(ROUNDS['main'])]
            verdicts = read_verdicts(main)
            speeds = tuning.compare_speeds(main)
            show_verdicts(verdicts)
            print(speeds.to_string())
            print(check_pairing(main, pd.read_parquet(tuning.OUT_OF_FOLD)).to_string())
            print(f'outcome: {read_outcome(verdicts, speeds)}')
        case 'arms':
            table = pd.read_parquet(SCORES)
            out_of_fold = pd.read_parquet(tuning.OUT_OF_FOLD)
            # the draw-count arm brings its own nulls, and the sparse arm reads the main round's
            readings = {
                'test': ['nulls', 'changes'],
                'draws': ['draws'],
                'sparse': ['nulls', 'sparse'],
            }
            columns = []
            for reading, rounds in readings.items():
                rows = table[table['round'].isin(rounds)]
                verdicts = read_verdicts(rows).set_index(['second', 'subgroup', 'axis'])['verdict']
                columns.append(verdicts.rename(reading))
                print(f'pairing: {reading}')
                print(check_pairing(rows, out_of_fold).to_string())
            arms = pd.concat(columns, axis=1)
            # the cells in which an arm that scored them reads otherwise than the test
            scored = arms[['draws', 'sparse']]
            otherwise = scored.notna() & scored.ne(arms['test'], axis=0)
            print(arms[otherwise.any(axis=1)].to_string())
            timing = table[table['round'] == 'timing']
            print(tuning.compare_speeds(timing).to_string())
            print('pairing: timing')
            print(check_pairing(timing, out_of_fold).to_string())
