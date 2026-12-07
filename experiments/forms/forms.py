"""forms.py runs the experiment that settles C2ST's classifier and the PIT distance's form.

It holds both methods of a pair to one rule on every perturbation axis:
the PIT distance vs W1 per parameter, with the mean difference and the sigma ratio beside them,
and the random forest, sbibm's network and BayesFlow's network for C2ST, read by the AUC.
On each problem of MixedBench's suite 1.1, the candidate half of each of the three chain splits
is changed along twelve axes, six sizes each, and scored against the reference half.
A metric detects a change when its score, averaged over the three splits,
exceeds the largest of its three null scores.
A pair's lead in a cell is the mean over problems of the difference in their shares of parameters
detected, read against a margin of 5 points with a bootstrap interval over problems.

pipeline:
---------
a problem's index in the suite's list and an axis, or the null
-> its four chains of global draws                           _readChains
-> its scores on the axis's sizes, or its null scores        scoreAxis, scoreNull
-> the suite's table, each score beside its null             collect
-> each problem's share of parameters detected per subgroup  detectionShares
-> each pair's leads per cell and verdicts per axis          readPair, readGrid
-> each classifier's CPU time against the ceiling            checkCeiling
-> the wins that count, a classifier's within the ceiling    listWins
-> W1's and the PIT distance's rates beside version 1's      checkContinuity

Run from the repo root, one problem per cluster task and one array per axis (run.sbatch):

    uv run --group experiments python experiments/forms/forms.py score \\
        --problems <mixedbench>/suite/1.1/problems.csv --references <mixedbench>/references/1.1 \\
        --task 17 --axis shift --work experiments/forms/work/v2
    uv run --group experiments python experiments/forms/forms.py collect \\
        --problems <mixedbench>/suite/1.1/problems.csv --work experiments/forms/work/v2

An extension's task adds `--size <size>` to its axis.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier

from bayesvet import agreement, nulls

# =====================================================================================
# the grid and the metrics
# =====================================================================================

Axis = Literal[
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
    'copula',
    'stuck',
]

# six sizes per axis, each double the last (for a factor, its excess over 1),
# placed so the 50% detection point falls between the third and the fourth:
# version 1's rates place it for shift, scale and permute (c457ddf's scores.parquet),
# and a W1 of 0.04 on a standard normal, near version 1's 50% cells, for bulk, tails and skew
SIZES: dict[Axis, tuple[float, ...]] = {
    'shift': (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4),  # reference SDs
    'inflate': (1.0125, 1.025, 1.05, 1.1, 1.2, 1.4),  # factor of the SD
    'deflate': (1.0125, 1.025, 1.05, 1.1, 1.2, 1.4),
    'flatten': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # bend in z ± bend z exp(-z²/2)
    'sharpen': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),
    'heavier': (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0),  # |log2 δ|
    'lighter': (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0),
    'skew': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # ε
    'permute': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # share of the rows
    'shrink': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # δ
    'copula': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # share of the rows
    'stuck': (0.005, 0.01, 0.02, 0.04, 0.08, 0.16),  # share of the draws
}

# the largest size of a bend or a share: a sharpening bend above 1 would break each column's
# order at its mean, flattening keeps sharpening's cap,
# and a stuck stretch fits in chain 0, half the candidate's draws
CAPS: dict[Axis, float] = {
    'flatten': 1.0,
    'sharpen': 1.0,
    'permute': 1.0,
    'shrink': 1.0,
    'copula': 1.0,
    'stuck': 0.5,
}

# an axis whose size is a factor of the SD, whose excess over 1 doubles
FACTORS: tuple[Axis, ...] = ('inflate', 'deflate')

# a joint axis reorders each column's own draws, which no metric per parameter can see
JOINT_AXES: tuple[Axis, ...] = ('permute', 'shrink', 'copula')

# W1 and the PIT distance compete, and the mean difference and the sigma ratio score beside them
PerParameter = Literal['w1', 'pit', 'mean_difference', 'sigma_ratio']
PER_PARAMETER: tuple[PerParameter, ...] = typing.get_args(PerParameter)

# each classifier's C2ST is scored by its AUC and by its balanced accuracy
Classifier = Literal['forest', 'sbibm', 'bayesflow']
CLASSIFIERS: tuple[Classifier, ...] = typing.get_args(Classifier)

# the suite's table of scores
SCORES = Path(__file__).parent / 'scores.parquet'

# =====================================================================================
# the run of one problem
# =====================================================================================


def scoreTask(
    problems: Path,
    references: Path,
    task: int,
    axis: Axis | Literal['null'],
    size: float | None,
    work: Path,
) -> None:
    """Scores the problem at the task's index in the suite's list on the axis's grid,
    on one size of its extension or on the null, into the axis's directory of the work directory.
    """
    problem = pd.read_csv(problems)['id'][task]
    chains, parameters = _readChains(references, problem)
    # seeded from the problem's id, the axis and the size, so a rerun of the task gives its table
    key = f'{problem}/{axis}/{size}'
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]))
    if axis == 'null':
        table = scoreNull(chains, parameters, rng)
        name = f'{task}.parquet'
    elif size is None:
        table = scoreAxis(chains, parameters, axis, SIZES[axis], rng)
        name = f'{task}.parquet'
    else:
        table = scoreAxis(chains, parameters, axis, (size,), rng)
        name = f'{task}-{size}.parquet'
    table.insert(0, 'problem', problem)
    directory = work / axis
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / name)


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


def scoreNull(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Each metric's score on each of the three chain splits, unperturbed,
    one row per metric and parameter.
    """
    scores = _scoreSplits(nulls.split_chains(chains), parameters, PER_PARAMETER, rng)
    table = scores.set_index(['metric', 'parameter', 'split'])['score'].unstack('split')
    table.columns = ['null_0', 'null_1', 'null_2']
    return table.reset_index()


def scoreAxis(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    axis: Axis,
    sizes: Sequence[float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Each metric's score under each size of the axis, averaged over the three chain splits,
    and each classifier's CPU seconds per scoring, one row per size, metric and parameter.
    """
    splits = nulls.split_chains(chains)
    readers = () if axis in JOINT_AXES else PER_PARAMETER
    tables = []
    for size in sizes:
        # every metric scores the same perturbed draws, so the pairs compare paired
        perturbed = []
        for candidate, reference in splits:
            changed = perturb(candidate, reference, axis, size, rng)  # (2s, p)
            perturbed.append((changed, reference))
        table = _scoreSplits(perturbed, parameters, readers, rng)
        table['size'] = size
        tables.append(table)
    scores = pd.concat(tables, ignore_index=True)
    cells = scores.groupby(['size', 'metric', 'parameter'], dropna=False, sort=False)
    table = cells[['score', 'cpu_seconds']].mean().reset_index()
    # a joint axis's rows name no parameter, and the column stays text to join the null's
    table['parameter'] = table['parameter'].astype('str')
    table.insert(0, 'axis', axis)
    return table


def _scoreSplits(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    parameters: list[str],
    readers: Sequence[PerParameter],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """The scores on each split's candidate and reference half by the metrics per parameter
    it names and by both statistics of every classifier, one row per split, metric and parameter.
    """
    rows = []
    for split, (candidate, reference) in enumerate(splits):
        for metric in readers:
            scores = _scorePerParameter(metric, candidate, reference)  # (p,)
            for parameter, score in zip(parameters, scores):
                rows.append(
                    {
                        'split': split,
                        'metric': metric,
                        'parameter': parameter,
                        'score': score,
                        'cpu_seconds': np.nan,
                    }
                )
        # the classifiers share the folds, so their paired differences carry no noise of the folds
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
        for classifier in CLASSIFIERS:
            seed = int(rng.integers(2**32))
            model = buildClassifier(classifier, len(parameters)).set_params(random_state=seed)
            auc, accuracy, seconds = classifierTest(model, candidate, reference, folds)
            for statistic, score in (('auc', auc), ('accuracy', accuracy)):
                rows.append(
                    {
                        'split': split,
                        'metric': f'{classifier}_{statistic}',
                        'parameter': None,
                        'score': score,
                        'cpu_seconds': seconds,
                    }
                )
    return pd.DataFrame(rows)


def _scorePerParameter(
    metric: PerParameter,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The metric's score of each parameter, a signed one by its size, as its null reads it."""
    match metric:
        case 'w1':
            return agreement.wasserstein(candidate, reference)  # (p,)
        case 'pit':
            return pitDistance(candidate, reference)  # (p,)
        case 'mean_difference':
            return np.abs(agreement.mean_difference(candidate, reference))  # (p,)
        case 'sigma_ratio':
            return np.abs(np.log(agreement.sigma_ratio(candidate, reference)))  # (p,)


# =====================================================================================
# the perturbations
# =====================================================================================


def perturb(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    axis: Axis,
    size: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws changed by one size of one axis."""
    match axis:
        case 'shift':
            # in the reference's SDs, with ddof=1 as agreement's unit
            return candidate + size * reference.std(axis=0, ddof=1)  # (s, p)
        case 'inflate':
            return _scale(candidate, size)
        case 'deflate':
            return _scale(candidate, 1 / size)
        case 'flatten':
            return _bendBulk(candidate, size)
        case 'sharpen':
            return _bendBulk(candidate, -size)
        case 'heavier':
            return _mapSinhArcsinh(candidate, 2**size, 0.0)
        case 'lighter':
            return _mapSinhArcsinh(candidate, 2**-size, 0.0)
        case 'skew':
            return _mapSinhArcsinh(candidate, 1.0, size)
        case 'permute':
            return _permuteColumns(candidate, size, rng)
        case 'shrink':
            return _shrinkCorrelations(candidate, size, rng)
        case 'copula':
            return _swapCopula(candidate, size, rng)
        case 'stuck':
            return _freezeStretch(candidate, size, rng)


def _scale(
    candidate: np.ndarray,  # (s, p)
    factor: float,
) -> np.ndarray:
    """The candidate's draws stretched by the factor around their mean."""
    mean = candidate.mean(axis=0)  # (p,)
    return mean + factor * (candidate - mean)  # (s, p)


def _bendBulk(
    candidate: np.ndarray,  # (s, p)
    bend: float,
) -> np.ndarray:
    """Each column of the candidate's draws, scaled to mean 0 and SD 1, mapped by
    z + bend z exp(-z²/2) and moved back to its mean and SD:
    a bend above 0 pushes the bulk away from the mean and flattens it,
    one below 0 pulls it in and sharpens it, while the far tails move only with the SD.
    The map is smooth, so it leaves no stretch of the bulk empty,
    and stays increasing for a bend from -1 to e^(3/2)/2.
    """
    z = _standardize(candidate)  # (s, p)
    bent = z + bend * z * np.exp(-(z**2) / 2)  # (s, p)
    return _restoreMoments(bent, candidate)  # (s, p)


def _restoreMoments(
    changed: np.ndarray,  # (s, p)
    candidate: np.ndarray,  # (s, p)
) -> np.ndarray:
    """The changed draws moved to the mean and SD of the candidate's."""
    return candidate.mean(axis=0) + candidate.std(axis=0, ddof=1) * _standardize(changed)


def _standardize(
    draws: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Each column of the draws scaled to mean 0 and SD 1, with ddof=1 as agreement's unit."""
    return (draws - draws.mean(axis=0)) / draws.std(axis=0, ddof=1)  # (s, p)


def _mapSinhArcsinh(
    candidate: np.ndarray,  # (s, p)
    delta: float,
    epsilon: float,
) -> np.ndarray:
    """Each column of the candidate's draws, scaled to mean 0 and SD 1, mapped by
    sinh(δ asinh z + ε) and moved back to its mean and SD:
    a δ above 1 gives heavier tails, below 1 lighter ones, and an ε above 0 a right skew.
    """
    # the sinh-arcsinh map (Jones & Pewsey, 2009), https://doi.org/10.1093/biomet/asp053
    mapped = np.sinh(delta * np.arcsinh(_standardize(candidate)) + epsilon)  # (s, p)
    return _restoreMoments(mapped, candidate)  # (s, p)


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


def _drawRows(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The indices of a random share of the candidate's rows."""
    s = len(candidate)
    return rng.choice(s, size=round(share * s), replace=False)  # (r,)


def _shrinkCorrelations(
    candidate: np.ndarray,  # (s, p)
    delta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws with every correlation of their normal scores shrunk
    by about a factor 1 - δ, each column keeping its own draws.
    """
    scores = _computeNormalScores(candidate)  # (s, p)
    # a copy with each column shuffled on its own carries no correlation,
    # and the weights keep each column's variance at 1
    shuffled = rng.permuted(scores, axis=0)  # (s, p)
    mixed = math.sqrt(1 - delta) * scores + math.sqrt(delta) * shuffled  # (s, p)
    return _reorderColumns(candidate, mixed)  # (s, p)


def _reorderColumns(
    draws: np.ndarray,  # (s, p)
    order: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Each column's draws placed in the order of the same column of order."""
    ranks = np.argsort(np.argsort(order, axis=0), axis=0)  # (s, p)
    return np.take_along_axis(np.sort(draws, axis=0), ranks, axis=0)  # (s, p)


def _computeNormalScores(
    draws: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Each draw's rank r among its column's s draws as the standard normal's (r - 1/2)/s quantile."""
    return norm.ppf((rankdata(draws, axis=0) - 0.5) / len(draws))  # (s, p)


def _swapCopula(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws with each column reordered within a share of the rows
    by a Gaussian draw with those rows' normal-score correlations,
    which keeps the linear correlations and loses any curved dependence.
    """
    rows = _drawRows(candidate, share, rng)  # (r,)
    correlations = np.corrcoef(_computeNormalScores(candidate[rows]), rowvar=False)  # (p, p)
    means = np.zeros(len(correlations))  # (p,)
    gaussian = rng.multivariate_normal(means, correlations, size=len(rows))  # (r, p)
    swapped = candidate.copy()  # (s, p)
    swapped[rows] = _reorderColumns(candidate[rows], gaussian)
    return swapped  # (s, p)


def _freezeStretch(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """The candidate's draws with a stretch of the first chain frozen at the stretch's first draw,
    as a sampler stuck in one state would leave them.
    The stretch holds a share of the candidate's draws and starts at a random draw,
    so the three chain splits, whose candidate halves all lead with chain 0, freeze different ones.
    """
    s = len(candidate)
    length = round(share * s)
    # the candidate half holds two chains of s/2 draws, so the stretch fits in the first
    start = int(rng.integers(s // 2 - length + 1))
    frozen = candidate.copy()  # (s, p)
    frozen[start : start + length] = candidate[start]
    return frozen  # (s, p)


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


def buildClassifier(classifier: Classifier, p: int) -> ClassifierMixin:
    """The classifier C2ST trains on the ranks of p parameters."""
    match classifier:
        case 'forest':
            # agreement.c2st's, with scikit-learn's defaults, its trees built on every CPU
            # of the task, which leaves its fits unchanged at a fixed seed
            return RandomForestClassifier(n_jobs=-1)
        case 'sbibm':
            # two layers of ten ReLU units per parameter, trained until the training loss stalls
            # (sbibm 1.1.0, https://github.com/sbi-benchmark/sbibm/blob/v1.1.0/sbibm/metrics/c2st.py)
            width = 10 * p
            return MLPClassifier(
                activation='relu', hidden_layer_sizes=(width, width), max_iter=10_000, solver='adam'
            )
        case 'bayesflow':
            # BayesFlow 2.1.1's network (https://github.com/bayesflow-org/bayesflow/blob/v2.1.1/
            # bayesflow/diagnostics/metrics/classifier_two_sample_test.py):
            # two layers of the smallest power of two above ten units per parameter,
            # stopped once the accuracy on a held-out fifth of the training draws stalls
            # for 5 epochs, at most 100 epochs, batches of 128 and a learning rate of 5e-4.
            # It differs from BayesFlow's in Adam for AdamW with weight decay and clipping,
            # a constant learning rate for a cosine schedule, ReLU for mish,
            # no residual connections, dropout or 5 epochs before stopping may begin,
            # and the ranks for standardized draws
            width = 2 ** math.ceil(math.log2(10 * p))
            return MLPClassifier(
                hidden_layer_sizes=(width, width),
                early_stopping=True,
                validation_fraction=0.2,
                n_iter_no_change=5,
                max_iter=100,
                batch_size=128,
                learning_rate_init=5e-4,
            )


def classifierTest(
    classifier: ClassifierMixin,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    folds: StratifiedKFold,
) -> tuple[float, float, float]:
    """agreement.c2st's recipe with another classifier, trained on each column's ranks
    over both samples: its AUC and its balanced accuracy over the folds, both from the same fits,
    and the CPU seconds the fits took.
    """
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(candidate), len(reference)])  # (s + s',)
    # each draw's rank r among the N pooled draws as (r - 1/2)/N, since the draws are finite
    features = (rankdata(pooled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    # CPU time adds up every thread, so a network's parallel matrix products count in full
    start = time.process_time()
    scores = cross_validate(
        classifier,
        features,
        labels,
        cv=folds,
        scoring=('roc_auc', 'balanced_accuracy'),
        error_score='raise',
    )
    seconds = time.process_time() - start
    auc = float(scores['test_roc_auc'].mean())
    accuracy = float(scores['test_balanced_accuracy'].mean())
    return auc, accuracy, seconds


# =====================================================================================
# the suite's table
# =====================================================================================


def collect(problems: Path, work: Path, scores: Path) -> None:
    """Joins each task's scores on every axis, its extension's included, to its problem's null
    in the suite's table, and fails on a task that is missing.
    """
    tasks = len(pd.read_csv(problems))
    tables = []
    for task in range(tasks):
        null = pd.read_parquet(work / 'null' / f'{task}.parquet')
        for axis in typing.get_args(Axis):
            extension = sorted((work / axis).glob(f'{task}-*.parquet'))
            for path in [work / axis / f'{task}.parquet', *extension]:
                table = pd.read_parquet(path)
                keys = ['problem', 'metric', 'parameter']
                joined = table.merge(null, how='left', on=keys, validate='many_to_one')
                if joined['null_0'].isna().any():
                    raise ValueError(f'{path} holds a score without a null')
                tables.append(joined)
    pd.concat(tables, ignore_index=True).to_parquet(scores)


# =====================================================================================
# the verdict
# =====================================================================================

# a lead of 5 points of detection rate is the smallest that matters, for every pair,
# axis and subgroup
MARGIN = 5.0

# the bootstrap's resamples of the problems
RESAMPLES = 10_000

# a classifier's win counts only within this factor of the cheapest's median CPU time
CEILING = 10.0

Verdict = Literal['better', 'worse', 'equivalent', 'inconclusive']

# the subgroups beside the whole suite: the parameter's class for the metrics per parameter,
# and the problem's number of parameters, whose last bin ends at the suite's largest
ParameterClass = Literal['fixed_effect', 'sd', 'correlation']
P_BINS = (1, 5, 15, 198)
P_LABELS = ('p_2_5', 'p_6_15', 'p_16_198')


def detectionShares(table: pd.DataFrame) -> pd.DataFrame:
    """Each problem's share of parameters on which a metric detects an axis's size, in points,
    in the whole suite and in each subgroup, one row per subgroup, problem, axis, size and metric.
    A score detects when it exceeds the largest of its three null scores,
    so a classifier's share is 0 or 100.
    """
    detected = 100.0 * (table['score'] > table[['null_0', 'null_1', 'null_2']].max(axis=1))
    # a classifier's row has no parameter and so no class
    classes = table['parameter'].dropna().map(_classifyParameter).reindex(table.index)
    subgroups = (pd.Series('all', index=table.index), classes, _binProblems(table))
    tables = []
    for labels in subgroups:
        keys = [table['problem'], labels.rename('subgroup'), table['axis'], table['size']]
        shares = detected.groupby([*keys, table['metric']]).mean()
        tables.append(shares.rename('share').reset_index())
    return pd.concat(tables, ignore_index=True)


def _binProblems(table: pd.DataFrame) -> pd.Series:
    """The bin of each row's problem by its number of parameters."""
    p = table.groupby('problem')['parameter'].transform('nunique')
    return pd.cut(p, bins=P_BINS, labels=P_LABELS).astype(str)


def _classifyParameter(name: str) -> ParameterClass:
    """A parameter's class, read off the name MixedBench gives it."""
    if name.startswith('sd[') or name == 'sigma':
        return 'sd'
    if name.startswith('cor['):
        return 'correlation'
    return 'fixed_effect'


def readPair(
    shares: pd.DataFrame,
    first: str,
    second: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A pair's cells on the grid and on the extension its own rule asks for,
    and its verdict per subgroup and axis, both read on the first metric.
    """
    extension = extendAxes(detectionRates(shares), first, second)
    scored = set(zip(shares['axis'], shares['size']))
    missing = [cell for cell in extension if cell not in scored]
    if missing:
        raise ValueError(f'the extension {missing} is not scored')
    return _readCells(shares, extension, first, second, rng)


def readGrid(
    shares: pd.DataFrame,
    first: str,
    second: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A reference arm's cells on the grid alone, and its verdict per subgroup and axis,
    both read on the first metric: an arm decides nothing, so it asks for no extension.
    """
    return _readCells(shares, [], first, second, rng)


def _readCells(
    shares: pd.DataFrame,
    extension: Sequence[tuple[Axis, float]],
    first: str,
    second: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A pair's cells on the grid and the extension, and its verdict per subgroup and axis."""
    cells = set(extension)
    for axis, sizes in SIZES.items():
        for size in sizes:
            cells.add((axis, size))
    read = [cell in cells for cell in zip(shares['axis'], shares['size'])]
    compared = compareCells(shares[read], first, second, rng)
    verdicts = compared.groupby(['subgroup', 'axis'])['verdict'].agg(list).map(readAxis)
    return compared, verdicts.reset_index()


def detectionRates(shares: pd.DataFrame) -> pd.DataFrame:
    """The mean of the problems' shares, the percentage of problems on which a metric detects
    an axis's size, one row per subgroup, axis, size and metric.
    """
    cells = shares.groupby(['subgroup', 'axis', 'size', 'metric'])['share'].mean()
    return cells.rename('rate').reset_index()


def extendAxes(rates: pd.DataFrame, first: str, second: str) -> list[tuple[Axis, float]]:
    """The sizes the extension adds for a pair before any lead is read:
    one more doubling at each end an axis's grid falls short of,
    where its suite-wide rate, averaged over the pair, stays at or above 10% or at or below 90%.
    """
    rows = rates[(rates['subgroup'] == 'all') & rates['metric'].isin([first, second])]
    curves = rows.groupby(['axis', 'size'])['rate'].mean()
    sizes = []
    for axis, curve in curves.groupby(level='axis'):
        grid = SIZES[axis]
        on_grid = curve[curve.index.get_level_values('size').isin(grid)]
        if on_grid.min() >= 10:
            sizes.append((axis, _stepSize(axis, grid[0], 0.5)))
        above = _stepSize(axis, grid[-1], 2.0)
        if on_grid.max() <= 90 and above <= CAPS.get(axis, math.inf):
            sizes.append((axis, above))
    return sizes


def _stepSize(axis: Axis, size: float, factor: float) -> float:
    """The size multiplied by the factor, for a factor of the SD its excess over 1."""
    if axis in FACTORS:
        return 1 + factor * (size - 1)
    return factor * size


def compareCells(
    shares: pd.DataFrame,
    first: str,
    second: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """The first metric's lead over the second in each cell of each subgroup: the mean over
    problems of its share minus the second's, in points, each problem weighted equally,
    with its 95% percentile bootstrap interval over problems and its verdict,
    one row per subgroup, axis and size.
    """
    keys = ['subgroup', 'problem', 'axis', 'size']
    firsts = shares[shares['metric'] == first]
    seconds = shares[shares['metric'] == second]
    paired = firsts.merge(seconds, on=keys, suffixes=('_first', '_second'))
    paired['lead'] = paired['share_first'] - paired['share_second']
    rows = []
    for subgroup, block in paired.groupby('subgroup'):
        leads = block.pivot(index='problem', columns=['axis', 'size'], values='lead')  # (n, cells)
        n = len(leads)
        # each resample counts how often it draws each problem
        counts = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)  # (resamples, n)
        means = counts @ leads.to_numpy() / n  # (resamples, cells)
        lows, highs = np.percentile(means, [2.5, 97.5], axis=0)  # (cells,) each
        for (axis, size), lead, low, high in zip(leads.columns, leads.mean(), lows, highs):
            rows.append(
                {
                    'subgroup': subgroup,
                    'axis': axis,
                    'size': size,
                    'lead': lead,
                    'low': low,
                    'high': high,
                    'verdict': readCell(low, high),
                }
            )
    return pd.DataFrame(rows)


def readCell(low: float, high: float) -> Verdict:
    """The verdict on the first method of a pair from the interval of its lead in a cell:
    better or worse once the interval clears the margin, equivalent while it lies within it.
    """
    if low >= MARGIN:
        return 'better'
    if high <= -MARGIN:
        return 'worse'
    if low > -MARGIN and high < MARGIN:
        return 'equivalent'
    return 'inconclusive'


def readAxis(cells: Sequence[Verdict]) -> Verdict:
    """The verdict on the first method of a pair over an axis's sizes:
    better at some size and worse at none, equivalent at every size, else inconclusive.
    """
    if 'better' in cells and 'worse' not in cells:
        return 'better'
    if 'worse' in cells and 'better' not in cells:
        return 'worse'
    if all(cell == 'equivalent' for cell in cells):
        return 'equivalent'
    return 'inconclusive'


def checkCeiling(table: pd.DataFrame) -> pd.DataFrame:
    """Each classifier's median CPU seconds per scoring, in the whole suite and per bin of p,
    and whether it lies within CEILING times the cheapest's, the bound on a win that counts,
    one row per subgroup and classifier.
    """
    # both statistics of a fit carry its seconds, so the AUC's rows count each fit once
    fits = table[table['metric'].str.endswith('_auc')]
    classifiers = fits['metric'].str.removesuffix('_auc').rename('classifier')
    bins = _binProblems(table)[fits.index]
    tables = []
    for labels in (pd.Series('all', index=fits.index), bins):
        medians = fits['cpu_seconds'].groupby([labels.rename('subgroup'), classifiers]).median()
        cheapest = medians.groupby(level='subgroup').transform('min')
        ceiling = medians.rename('seconds').to_frame()
        ceiling['within'] = medians <= CEILING * cheapest
        tables.append(ceiling.reset_index())
    return pd.concat(tables, ignore_index=True)


def listWins(verdicts: pd.DataFrame, ceiling: pd.DataFrame) -> pd.DataFrame:
    """The wins that count: each subgroup and axis on which a method reads better than its rival,
    a classifier's only where its CPU time lies within the ceiling,
    one row per method, rival, subgroup and axis.
    """
    # a pair's verdict is on its first method, so a worse is the second's win
    better = verdicts[verdicts['verdict'] == 'better']
    worse = verdicts[verdicts['verdict'] == 'worse']
    wins = pd.concat(
        [
            better.rename(columns={'first': 'method', 'second': 'rival'}),
            worse.rename(columns={'second': 'method', 'first': 'rival'}),
        ],
        ignore_index=True,
    )
    # a classifier's verdicts are read on its AUC
    beyond = ceiling[~ceiling['within']]
    costly = set(zip(beyond['subgroup'], beyond['classifier'] + '_auc'))
    counted = [cell not in costly for cell in zip(wins['subgroup'], wins['method'])]
    return wins.loc[counted, ['method', 'rival', 'subgroup', 'axis']].reset_index(drop=True)


# =====================================================================================
# the continuity with version 1
# =====================================================================================

# the cells both versions' grids hold, where W1 and the PIT distance draw nothing at random
SHARED_CELLS = (('shift', 0.05), ('shift', 0.1), ('shift', 0.2), ('inflate', 1.1), ('deflate', 1.1))


def checkContinuity(table: pd.DataFrame, version_1: pd.DataFrame) -> pd.DataFrame:
    """W1's and the PIT distance's detection rates on the cells both versions share,
    over the problems the table holds, beside version 1's from its table at c457ddf,
    one row per axis, size and metric. Raises once a rate differs.
    """
    previous = version_1.rename(columns={'perturbation': 'axis'})
    previous = previous[previous['problem'].isin(table['problem'])]
    cells = pd.DataFrame(SHARED_CELLS, columns=['axis', 'size'])
    columns = {}
    for name, scores in (('version_1', previous), ('version_2', table)):
        shared = scores[scores['metric'].isin(['w1', 'pit'])].merge(cells)
        rates = detectionRates(detectionShares(shared))
        rates = rates[rates['subgroup'] == 'all'].set_index(['axis', 'size', 'metric'])
        columns[name] = rates['rate']
    compared = pd.DataFrame(columns)
    differing = compared[compared['version_1'] != compared['version_2']]
    if len(differing) > 0:
        raise ValueError(f"version 2 moves version 1's rates:\n{differing}")
    return compared.reset_index()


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
    parser.add_argument('--axis', choices=[*typing.get_args(Axis), 'null'],
                        help='the axis a task scores, or null for the unperturbed splits')
    parser.add_argument('--size', type=float, help="one size of the axis's extension")
    parser.add_argument('--work', type=Path, required=True, help="the tasks' tables")
    # fmt: on
    args = parser.parse_args()
    if args.axis == 'null' and args.size is not None:
        parser.error('the null takes no size')
    match args.step:
        case 'score':
            scoreTask(args.problems, args.references, args.task, args.axis, args.size, args.work)
        case 'collect':
            collect(args.problems, args.work, SCORES)
