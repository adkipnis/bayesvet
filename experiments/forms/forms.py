"""forms.py runs the experiment that settles C2ST's classifier and the PIT distance's form.

MixedBench's ADR 0005 fixed three rules before the run, each read on detection rates:
whether sbibm's network detects broken correlations more often than the forest,
whether MetaBeta's five quantiles detect a changed marginal more often than the PIT distance's area,
and whether the PIT distance detects a changed marginal more often than W1.
On each problem of MixedBench's suite 1.1, two of the reference's four chains are perturbed
and scored against the other two, and a metric detects a perturbation
when its score, averaged over the three splits, exceeds the largest of its three null scores.
A second arm, its rules fixed before it ran, asks two more questions of the PIT distance:
whether it detects a change confined to the bulk more often than W1,
and whether its floor lies near its median floor on more of the suite's parameters.

pipeline:
---------
a problem's index in the suite's list
-> its four chains of global draws                  _readChains
-> its null and perturbed scores, one table         scoreProblem
-> the suite's table, beside this script            collect
-> each metric's detection rate per perturbation    detectionRates
-> each rule's largest lead and trail               margins
-> each metric's share of floors near its median    floorShares

Run from the repo root, one problem per cluster task, the paths into a MixedBench checkout:

    uv run --group experiments python experiments/forms/forms.py score \\
        --problems <mixedbench>/suite/1.1/problems.csv --references <mixedbench>/references/1.1 \\
        --task 17 --work experiments/forms/work
    uv run --group experiments python experiments/forms/forms.py collect \\
        --problems <mixedbench>/suite/1.1/problems.csv --work experiments/forms/work

The bulk arm adds `--bulk` to both steps, with its own work directory.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

from bayesvet import agreement, nulls

# =====================================================================================
# the grid and the metrics
# =====================================================================================

Perturbation = Literal['shift', 'inflate', 'deflate', 'gaussian', 'permute', 'flatten', 'sharpen']

# MixedBench's ADR 0005 fixed the grid before the run:
# a shift in reference SDs, a factor of the scale, and a share of the rows
GRID: tuple[tuple[Perturbation, float], ...] = (
    ('shift', 0.05),
    ('shift', 0.1),
    ('shift', 0.2),
    ('shift', 0.5),
    ('inflate', 1.1),
    ('inflate', 1.25),
    ('inflate', 1.5),
    ('inflate', 2.0),
    ('deflate', 1.1),
    ('deflate', 1.25),
    ('deflate', 1.5),
    ('deflate', 2.0),
    ('gaussian', 0.25),
    ('gaussian', 0.5),
    ('gaussian', 1.0),
    ('permute', 0.25),
    ('permute', 0.5),
    ('permute', 1.0),
)

# the bulk arm changes only the draws between the quartiles, where the PIT distance weighs most,
# by a share of the way to their targets
BULK: tuple[tuple[Perturbation, float], ...] = (
    ('flatten', 0.1),
    ('flatten', 0.25),
    ('flatten', 0.5),
    ('flatten', 1.0),
    ('sharpen', 0.1),
    ('sharpen', 0.25),
    ('sharpen', 0.5),
    ('sharpen', 1.0),
)

Metric = Literal['w1', 'pit', 'quantiles', 'forest', 'mlp']

# the rules on the PIT distance's form and on W1 read the metrics per parameter
# under every change of a marginal
MARGINAL: tuple[Metric, ...] = ('w1', 'pit', 'quantiles')

# the rule on the classifier reads the joint metrics under the permuted columns
JOINT: tuple[Metric, ...] = ('forest', 'mlp')

# the suite's tables of scores, one per grid
SCORES = Path(__file__).parent / 'scores.parquet'
BULK_SCORES = Path(__file__).parent / 'bulk.parquet'

# =====================================================================================
# the run of one problem
# =====================================================================================


def scoreTask(
    problems: Path,
    references: Path,
    task: int,
    work: Path,
    grid: Sequence[tuple[Perturbation, float]],
) -> None:
    """Scores the problem at the task's index in the suite's list into the work directory."""
    problem = pd.read_csv(problems)['id'][task]
    chains, parameters = _readChains(references, problem)
    # seeded from the problem's id, so a rerun of the task gives its table again
    seed = int.from_bytes(hashlib.sha256(problem.encode()).digest()[:8])
    table = scoreProblem(chains, parameters, grid, np.random.default_rng(seed))
    table.insert(0, 'problem', problem)
    table.to_parquet(work / f'{task}.parquet')


def _readChains(references: Path, problem: str) -> tuple[np.ndarray, list[str]]:
    """The reference's four chains of the problem's global draws, and the parameters' names."""
    # MixedBench names a problem's directory by the first 16 hex digits of its id's SHA-256
    directory = references / hashlib.sha256(problem.encode()).hexdigest()[:16]
    table = pd.read_parquet(directory / 'globals.parquet').sort_values(['chain', 'draw'])
    parameters = [column for column in table.columns if column not in ('chain', 'draw')]
    chains = table[parameters].to_numpy().reshape(table['chain'].nunique(), -1, len(parameters))
    return chains, parameters  # (4, s, p)


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def scoreProblem(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    grid: Sequence[tuple[Perturbation, float]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Each metric's three null scores, and its scores under each perturbation of the grid
    a rule reads it on, averaged over the three splits,
    one row per metric, parameter, perturbation and size.
    """
    splits = nulls.splitChains(chains)
    null_scores = {}
    # in one fixed order, so a rerun of a grid draws the same seeds
    for metric in MARGINAL + JOINT:
        if any(metric in _selectMetrics(perturbation) for perturbation, _ in grid):
            null_scores[metric] = _scoreSplits(metric, splits, rng)  # (3, p) or (3, 1)
    rows = []
    for perturbation, size in grid:
        # every metric scores the same perturbed draws, so the rules compare them paired
        perturbed = []
        for candidate, reference in splits:
            changed = perturb(candidate, reference, perturbation, size, rng)  # (2s, p)
            perturbed.append((changed, reference))
        for metric in _selectMetrics(perturbation):
            scores = _scoreSplits(metric, perturbed, rng)  # (3, p) or (3, 1)
            names = parameters if metric in MARGINAL else [None]
            for column, name in enumerate(names):
                null = null_scores[metric][:, column]  # (3,)
                rows.append(
                    {
                        'metric': metric,
                        'parameter': name,
                        'perturbation': perturbation,
                        'size': size,
                        'score': scores[:, column].mean(),
                        'null_0': null[0],
                        'null_1': null[1],
                        'null_2': null[2],
                    }
                )
    return pd.DataFrame(rows)


def _selectMetrics(perturbation: Perturbation) -> tuple[Metric, ...]:
    """The metrics a rule reads on the perturbation: the joint ones on the permuted columns,
    the ones per parameter on every change of a marginal.
    """
    return JOINT if perturbation == 'permute' else MARGINAL


def _scoreSplits(
    metric: Metric,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    """The metric's scores on each split's candidate and reference half."""
    scores = []
    for candidate, reference in splits:
        match metric:
            case 'w1':
                scores.append(agreement.wasserstein(candidate, reference))
            case 'pit':
                scores.append(pitDistance(candidate, reference))
            case 'quantiles':
                scores.append(quantileDistance(candidate, reference))
            case 'forest':
                scores.append([agreement.c2st(candidate, reference, rng)])
            case 'mlp':
                scores.append([c2stMlp(candidate, reference, rng)])
    return np.array(scores)  # (3, p) or (3, 1)


# =====================================================================================
# the perturbations
# =====================================================================================


def perturb(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    perturbation: Perturbation,
    size: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws changed by one perturbation of the grid."""
    match perturbation:
        case 'shift':
            # in the reference's SDs, with ddof=1 as agreement's unit
            return candidate + size * reference.std(axis=0, ddof=1)  # (s, p)
        case 'inflate':
            return _scale(candidate, size)
        case 'deflate':
            return _scale(candidate, 1 / size)
        case 'gaussian':
            return _replaceByGaussian(candidate, size, rng)
        case 'permute':
            return _permuteColumns(candidate, size, rng)
        case 'flatten' | 'sharpen':
            return _moveBulk(candidate, perturbation, size)


def _scale(
    candidate: np.ndarray,  # (s, p)
    factor: float,
) -> np.ndarray:
    """The candidate's draws stretched by the factor around their mean."""
    mean = candidate.mean(axis=0)  # (p,)
    return mean + factor * (candidate - mean)  # (s, p)


def _replaceByGaussian(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws with a share of the rows drawn anew,
    each column from a Gaussian of its mean and SD.
    """
    rows = _drawRows(candidate, share, rng)  # (r,)
    mean = candidate.mean(axis=0)  # (p,)
    sd = candidate.std(axis=0, ddof=1)  # (p,)
    replaced = candidate.copy()  # (s, p)
    replaced[rows] = rng.normal(mean, sd, (len(rows), candidate.shape[1]))
    return replaced  # (s, p)


def _permuteColumns(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws with each column shuffled on its own within a share of the rows."""
    rows = _drawRows(candidate, share, rng)  # (r,)
    permuted = candidate.copy()  # (s, p)
    permuted[rows] = rng.permuted(candidate[rows], axis=0)
    return permuted  # (s, p)


def _moveBulk(
    candidate: np.ndarray,  # (s, p)
    perturbation: Literal['flatten', 'sharpen'],
    share: float,
) -> np.ndarray:
    """The candidate's draws between its quartiles moved a share of the way to their targets:
    the quartile on their side of the median to flatten the peak, the median to sharpen it.
    Every draw keeps its rank, and the tails stay in place.
    """
    lower, median, upper = np.quantile(candidate, [0.25, 0.5, 0.75], axis=0)  # (p,) each
    match perturbation:
        case 'flatten':
            targets = np.where(candidate < median, lower, upper)  # (s, p)
        case 'sharpen':
            targets = np.broadcast_to(median, candidate.shape)  # (s, p)
    bulk = (candidate > lower) & (candidate < upper)  # (s, p)
    moved = candidate + share * (targets - candidate)  # (s, p)
    return np.where(bulk, moved, candidate)  # (s, p)


def _drawRows(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The indices of a random share of the candidate's rows."""
    s = len(candidate)
    return rng.choice(s, size=round(share * s), replace=False)  # (r,)


# =====================================================================================
# the challengers
# =====================================================================================


def pitDistance(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Twice the area between the distribution function of the reference draws' PITs
    and the diagonal (0 for equal distributions, 1 for disjoint samples).
    """
    pits = _computePits(candidate, reference)  # (s', p)
    p = reference.shape[1]
    # the PITs' distribution function is a staircase: k/s' from the k-th to the (k+1)-th smallest
    ordered = np.sort(pits, axis=0)  # (s', p)
    starts = np.concatenate([np.zeros((1, p)), ordered])  # (s' + 1, p)
    ends = np.concatenate([ordered, np.ones((1, p))])  # (s' + 1, p)
    heights = np.arange(len(reference) + 1)[:, None] / len(reference)  # (s' + 1, 1)
    gap_at_end = ends - heights  # (s' + 1, p)
    gap_at_start = starts - heights  # (s' + 1, p)
    # twice the area between a step of height c from a to b and the diagonal
    # is the integral of 2|u - c| from a to b: (b - c)|b - c| - (a - c)|a - c|
    twice_areas = gap_at_end * np.abs(gap_at_end) - gap_at_start * np.abs(gap_at_start)
    return twice_areas.sum(axis=0)  # (p,)


# the five quantiles of MetaBeta's rank-MAD
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def quantileDistance(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The mean gap between five quantiles of the reference draws' PITs and a uniform's
    (0 if the PITs are uniform, 0.5 if the samples are disjoint).
    It follows MetaBeta's rank-MAD (metabeta's experiments/evaluation/real_posterior.py),
    but per parameter instead of pooled over a problem's parameters.
    """
    pits = _computePits(candidate, reference)  # (s', p)
    quantiles = np.quantile(pits, QUANTILES, axis=0)  # (5, p)
    gaps = np.abs(quantiles - np.array(QUANTILES)[:, None])  # (5, p)
    return gaps.mean(axis=0)  # (p,)


def _computePits(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Each reference draw's probability integral transform (PIT):
    its share of the candidate's draws below it, a tie counting half.
    """
    pits = np.empty(reference.shape)  # (s', p)
    p = reference.shape[1]
    for parameter in range(p):
        ordered = np.sort(candidate[:, parameter])
        below = np.searchsorted(ordered, reference[:, parameter], side='left')
        at_or_below = np.searchsorted(ordered, reference[:, parameter], side='right')
        pits[:, parameter] = (below + at_or_below) / 2 / len(ordered)
    return pits  # (s', p)


def c2stMlp(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
) -> float:
    """C2ST with sbibm's network in place of the forest: two layers of ten ReLU units per parameter
    (sbibm 1.1.0, https://github.com/sbi-benchmark/sbibm/blob/v1.1.0/sbibm/metrics/c2st.py).
    """
    p = candidate.shape[1]
    network = MLPClassifier(
        activation='relu', hidden_layer_sizes=(10 * p, 10 * p), max_iter=10_000, solver='adam'
    )
    return classifierTest(network, candidate, reference, rng)


def classifierTest(
    classifier: ClassifierMixin,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
) -> float:
    """agreement.c2st's recipe with another classifier: its balanced accuracy over five
    stratified folds, trained on each column's ranks over both samples.
    """
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(candidate), len(reference)])  # (s + s',)
    # each draw's rank r among the N pooled draws as (r - 1/2)/N, since the draws are finite
    features = (rankdata(pooled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    seeded = clone(classifier).set_params(random_state=int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    scores = cross_val_score(
        seeded, features, labels, cv=folds, scoring='balanced_accuracy', error_score='raise'
    )
    return float(scores.mean())


# =====================================================================================
# the suite's table
# =====================================================================================


def collect(problems: Path, work: Path, scores: Path) -> None:
    """Writes every task's table into the suite's, and fails on a task that is missing."""
    tasks = len(pd.read_csv(problems))
    tables = [pd.read_parquet(work / f'{task}.parquet') for task in range(tasks)]
    pd.concat(tables, ignore_index=True).to_parquet(scores)


# =====================================================================================
# the detection rule and the margins
# =====================================================================================


def detectionRates(table: pd.DataFrame) -> pd.DataFrame:
    """The percentage of problems on which each metric detects each perturbation and size.
    A score detects it when it exceeds the largest of its three null scores,
    and a problem counts by the share of its parameters on which a metric detects it.
    """
    largest_null = table[['null_0', 'null_1', 'null_2']].max(axis=1)
    detected = (table['score'] > largest_null).astype(float)
    cells = [table['metric'], table['perturbation'], table['size']]
    shares = detected.groupby([table['problem'], *cells]).mean()
    rates = 100 * shares.groupby(level=['metric', 'perturbation', 'size']).mean()
    return rates.rename('rate').reset_index()


def margins(rates: pd.DataFrame, default: Metric, challenger: Metric) -> tuple[float, float]:
    """The challenger's largest lead over the default and its largest trail behind it,
    in points of detection rate over the perturbations and sizes both metrics are read on.
    """
    cells = rates.pivot_table(index=['perturbation', 'size'], columns='metric', values='rate')
    gaps = (cells[challenger] - cells[default]).dropna()
    return float(gaps.max()), float(-gaps.min())


# a floor within this factor of the metric's median floor reads as the usual floor
FLOOR_FACTOR = 1.5


def floorShares(table: pd.DataFrame) -> pd.Series:
    """The percentage of the suite's parameters whose floor, the mean of its three null scores,
    lies within FLOOR_FACTOR of the metric's median floor, so that a raw score reads alike on them.
    """
    parameters = table.drop_duplicates(['metric', 'problem', 'parameter'])
    floors = parameters[['null_0', 'null_1', 'null_2']].mean(axis=1)
    ratios = floors / floors.groupby(parameters['metric']).transform('median')
    within = (ratios >= 1 / FLOOR_FACTOR) & (ratios <= FLOOR_FACTOR)
    return 100 * within.groupby(parameters['metric']).mean()


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description='The forms experiment over suite 1.1.')
    parser.add_argument('step', choices=['score', 'collect'])
    parser.add_argument('--problems', type=Path, required=True, help="the suite's problems.csv")
    parser.add_argument('--references', type=Path, help="the suite's reference directory")
    parser.add_argument('--task', type=int, help="the problem's index in the list")
    parser.add_argument('--work', type=Path, required=True, help="the tasks' tables")
    parser.add_argument('--bulk', action='store_true', help="the bulk arm's grid")
    # fmt: on
    args = parser.parse_args()
    if args.bulk:
        grid, scores = BULK, BULK_SCORES
    else:
        grid, scores = GRID, SCORES
    match args.step:
        case 'score':
            scoreTask(args.problems, args.references, args.task, args.work, grid)
        case 'collect':
            collect(args.problems, args.work, scores)
