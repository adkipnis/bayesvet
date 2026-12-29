"""forms.py runs the experiment that picks the classifier of the classifier two-sample test
(C2ST) and decides whether the PIT distance adds anything to the Wasserstein-1 distance (W1).

Each problem of MixedBench's suite 1.1 comes with four chains of reference draws.
In each of the three ways to split them into two halves, the experiment changes the candidate
half along one of twelve axes (six sizes each) and scores it against the reference half.
A metric detects a change when its score, averaged over the three splits, exceeds the largest of
its three null scores (i.e. its scores on the unchanged splits).
Two methods are compared by their shares of parameters detected, averaged over problems, with a
bootstrap interval over tables (whose problems share their data) and a margin of 5 points.
The PIT distance (based on the probability integral transform) is compared with W1, and the mean
difference and the sigma ratio are read beside them.
The random forest is compared with the tuned multilayer perceptron (MLP), each read by the area
under the curve (AUC) of its C2ST.

pipeline:
---------
a problem and an axis (or the null)
-> the four chains of its global draws                  read_chains
-> its scores on the sizes of the axis (or its nulls)   score_axis, score_null
-> one table of the suite, each score beside its null   collect
-> the share of parameters detected per problem         detect_changes
-> the leads per cell and the verdicts per axis         read_pair
-> the CPU time of each classifier against a ceiling    check_ceiling
-> the wins that count                                  list_wins
-> the wins over every rival                            list_best

Run from the repo root, one problem per cluster task and one array per axis (run.sbatch):

    uv run --group experiments python experiments/forms/forms.py score \\
        --problems <mixedbench>/suite/1.1/problems.csv --references <mixedbench>/references/1.1 \\
        --task 17 --axis shift --work experiments/forms/work/v4
    uv run --group experiments python experiments/forms/forms.py collect \\
        --problems <mixedbench>/suite/1.1/problems.csv --work experiments/forms/work/v4
    uv run --group experiments python experiments/forms/forms.py extend

Each size that `extend` prints adds `--size <size>` to a task of its axis, and `collect` runs again.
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

from bayesvet import agreement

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

# the axes and the null (i.e. the unchanged chain splits), each of which a task scores
AxisOrNull = Literal[Axis, 'null']

# six sizes per axis, each double the last (for a factor, its excess over 1 doubles).
# The 50% detection point falls between the third and the fourth size. The rates of version 1
# (scores.parquet at c457ddf) place it for shift, scale and permute, and a W1 of 0.04 on a
# standard normal (near the 50% cells of version 1) places it for the bulk, the tails and skew
SIZES: dict[Axis, tuple[float, ...]] = {
    'shift': (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4),  # reference SDs
    'inflate': (1.0125, 1.025, 1.05, 1.1, 1.2, 1.4),  # factor of the SD
    'deflate': (1.0125, 1.025, 1.05, 1.1, 1.2, 1.4),
    'flatten': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # b in z ± b z exp(-z²/2)
    'sharpen': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),
    'heavier': (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0),  # |log2 δ|
    'lighter': (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0),
    'skew': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # ε
    'permute': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # share of the rows
    'shrink': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # δ
    'copula': (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0),  # share of the rows
    'stuck': (0.005, 0.01, 0.02, 0.04, 0.08, 0.16),  # share of the draws
}

# the largest size an extension may reach. A sharpening bend above 1 would break the order of
# each column at its mean, and flattening keeps the same cap. A stuck stretch must fit in chain 0
# (i.e. half the candidate draws)
CAPS: dict[Axis, float] = {
    'flatten': 1.0,
    'sharpen': 1.0,
    'permute': 1.0,
    'shrink': 1.0,
    'copula': 1.0,
    'stuck': 0.5,
}

# the axes whose size is a factor of the SD (i.e. its excess over 1 doubles)
FACTORS: tuple[Axis, ...] = ('inflate', 'deflate')

# the joint axes reorder the draws within each column, which no metric per parameter can see
JOINT_AXES: tuple[Axis, ...] = ('permute', 'shrink', 'copula')

# W1 and the PIT distance compete, while the bias and the sigma ratio are read beside
PerParameter = Literal['w1', 'pit', 'bias', 'sigma_ratio']
PER_PARAMETER: tuple[PerParameter, ...] = typing.get_args(PerParameter)

# the classifiers of C2ST, each scored by its AUC and its balanced accuracy
Classifier = Literal['forest', 'mlp']
CLASSIFIERS: tuple[Classifier, ...] = typing.get_args(Classifier)

# the chains of the candidate half and of the reference half in each split, as the nulls split them
SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

# the scores of a metric on the three unchanged chain splits
NULLS = ('null_0', 'null_1', 'null_2')

# the table of scores over the suite
SCORES = Path(__file__).parent / 'scores.parquet'

# =====================================================================================
# the rules of the verdict
# =====================================================================================

# the smallest lead in detection rate that matters (in points), for every pair, axis and
# subgroup
MARGIN = 5.0

# the bootstrap resamples of the problems
RESAMPLES = 10_000

# a win of a classifier counts only within this factor of the cheapest median CPU time
CEILING = 10.0

# the pairs the experiment compares, each of which asks for its own extensions
PAIRS = (('pit', 'w1'), ('forest_auc', 'mlp_auc'))

Verdict = Literal['better', 'worse', 'equivalent', 'inconclusive']

# the subgroups beside the whole suite: the class of a parameter (for the metrics per parameter)
# and the number of parameters of a problem, whose last bin ends at the largest in the suite
ParameterClass = Literal['fixed_effect', 'sd', 'correlation']
P_BINS = (1, 5, 15, 198)
P_LABELS = ('p_2_5', 'p_6_15', 'p_16_198')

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
    """Changes the candidate draws by one size of the axis."""
    match axis:
        case 'shift':
            # in reference SDs, with ddof=1 as in agreement
            return candidate + size * reference.std(axis=0, ddof=1)  # (s, p)
        case 'inflate':
            return _scale(candidate, size)
        case 'deflate':
            return _scale(candidate, 1 / size)
        case 'flatten':
            return _bend_bulk(candidate, size)
        case 'sharpen':
            return _bend_bulk(candidate, -size)
        case 'heavier':
            return _map_sinh_arcsinh(candidate, 2**size, 0.0)
        case 'lighter':
            return _map_sinh_arcsinh(candidate, 2**-size, 0.0)
        case 'skew':
            return _map_sinh_arcsinh(candidate, 1.0, size)
        case 'permute':
            return _permute_columns(candidate, size, rng)
        case 'shrink':
            return _shrink_correlations(candidate, size, rng)
        case 'copula':
            return _swap_copula(candidate, size, rng)
        case 'stuck':
            return _freeze_stretch(candidate, size, rng)


def _scale(
    candidate: np.ndarray,  # (s, p)
    factor: float,
) -> np.ndarray:
    """Stretches the draws around their mean by the factor."""
    mean = candidate.mean(axis=0)  # (p,)
    return mean + factor * (candidate - mean)  # (s, p)


def _bend_bulk(
    candidate: np.ndarray,  # (s, p)
    bend: float,
) -> np.ndarray:
    """Bends the bulk of each standardized column, which keeps its mean and SD.
    A bend above 0 pushes the bulk away from the mean (i.e. flattens it), and a bend below 0 pulls
    it in (i.e. sharpens it). The far tails move only with the SD.
    The map is smooth, so it leaves no gap in the bulk, and it stays increasing for a bend from -1
    to e^(3/2)/2.
    """
    z = _standardize(candidate)  # (s, p)
    bent = z + bend * z * np.exp(-(z**2) / 2)  # (s, p)
    return _restore_moments(bent, candidate)  # (s, p)


def _standardize(
    draws: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Scales each column to mean 0 and SD 1, with ddof=1 as in agreement."""
    return (draws - draws.mean(axis=0)) / draws.std(axis=0, ddof=1)  # (s, p)


def _restore_moments(
    changed: np.ndarray,  # (s, p)
    candidate: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Moves the changed draws back to the mean and SD of the candidate."""
    return candidate.mean(axis=0) + candidate.std(axis=0, ddof=1) * _standardize(changed)


def _map_sinh_arcsinh(
    candidate: np.ndarray,  # (s, p)
    delta: float,
    epsilon: float,
) -> np.ndarray:
    """Applies the sinh-arcsinh map to each standardized column, which keeps its mean and SD
    (Jones & Pewsey, 2009). A δ above 1 gives heavier tails and a δ below 1 lighter ones, while an
    ε above 0 skews to the right.
    """
    # sinh(δ asinh z + ε) (https://doi.org/10.1093/biomet/asp053)
    mapped = np.sinh(delta * np.arcsinh(_standardize(candidate)) + epsilon)  # (s, p)
    return _restore_moments(mapped, candidate)  # (s, p)


def _permute_columns(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffles each column on its own within a random share of the rows."""
    rows = _draw_rows(candidate, share, rng)  # (rows,)
    permuted = candidate.copy()  # (s, p)
    permuted[rows] = rng.permuted(candidate[rows], axis=0)
    return permuted  # (s, p)


def _draw_rows(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draws the indices of a random share of the rows."""
    s = len(candidate)
    return rng.choice(s, size=round(share * s), replace=False)  # (rows,)


def _shrink_correlations(
    candidate: np.ndarray,  # (s, p)
    delta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shrinks every correlation of the normal scores by about a factor 1 - δ, while each column
    keeps its own draws.
    """
    scores = _compute_normal_scores(candidate)  # (s, p)
    # the columns shuffled on their own carry no correlation, and the weights keep the variance of
    # each column at 1
    shuffled = rng.permuted(scores, axis=0)  # (s, p)
    mixed = math.sqrt(1 - delta) * scores + math.sqrt(delta) * shuffled  # (s, p)
    return _reorder_columns(candidate, mixed)  # (s, p)


def _compute_normal_scores(
    draws: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Computes the normal scores of each column (i.e. standard normal quantiles of the ranks)."""
    return norm.ppf((rankdata(draws, axis=0) - 0.5) / len(draws))  # (s, p)


def _reorder_columns(
    draws: np.ndarray,  # (s, p)
    order: np.ndarray,  # (s, p)
) -> np.ndarray:
    """Sorts each column of the draws into the order of the same column of `order`."""
    ranks = np.argsort(np.argsort(order, axis=0), axis=0)  # (s, p)
    return np.take_along_axis(np.sort(draws, axis=0), ranks, axis=0)  # (s, p)


def _swap_copula(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reorders each column within a random share of the rows by a Gaussian draw with the
    correlations of their normal scores. Thus, the linear correlations stay, while any curved
    dependence is lost.
    """
    rows = _draw_rows(candidate, share, rng)  # (rows,)
    correlations = np.corrcoef(_compute_normal_scores(candidate[rows]), rowvar=False)  # (p, p)
    means = np.zeros(len(correlations))  # (p,)
    gaussian = rng.multivariate_normal(means, correlations, size=len(rows))  # (rows, p)
    swapped = candidate.copy()  # (s, p)
    swapped[rows] = _reorder_columns(candidate[rows], gaussian)
    return swapped  # (s, p)


def _freeze_stretch(
    candidate: np.ndarray,  # (s, p)
    share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Freezes a stretch of the first chain at its first draw, as a stuck sampler would.
    The stretch holds a share of the draws and starts at a random draw. Thus, the three chain splits
    (whose candidate halves all start with chain 0) freeze different stretches.
    """
    s = len(candidate)
    length = round(share * s)
    # the candidate half holds two chains of s/2 draws, and the stretch fits in the first
    start = int(rng.integers(s // 2 - length + 1))
    frozen = candidate.copy()  # (s, p)
    frozen[start : start + length] = candidate[start]
    return frozen  # (s, p)


# =====================================================================================
# the PIT distance and the classifiers
# =====================================================================================


def pit_distance(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Computes twice the area between the diagonal and the distribution function of the PITs of
    the reference draws (0 for equal distributions, 1 if one sample lies entirely above the
    other).
    """
    pits = _compute_pits(candidate, reference)  # (s', p)
    p = reference.shape[1]
    # the distribution function of the PITs is a staircase, k/s' from the k-th to the (k+1)-th PIT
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


def _compute_pits(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Computes the probability integral transform (PIT) of each reference draw (i.e. the share of
    candidate draws below it, with a tie counting half).
    """
    pits = np.empty(reference.shape)  # (s', p)
    p = reference.shape[1]
    for parameter in range(p):
        ordered = np.sort(candidate[:, parameter])
        below = np.searchsorted(ordered, reference[:, parameter], side='left')
        at_or_below = np.searchsorted(ordered, reference[:, parameter], side='right')
        pits[:, parameter] = (below + at_or_below) / 2 / len(ordered)
    return pits  # (s', p)


def build_classifier(classifier: Classifier) -> ClassifierMixin:
    """Builds the classifier that C2ST trains on the ranks, as agreement.c2st does."""
    match classifier:
        case 'forest':
            # scikit-learn's defaults with leaves of at least 5 draws, as the tuning picked
            return RandomForestClassifier(min_samples_leaf=5)
        case 'mlp':
            # scikit-learn's defaults at the learning rate the tuning picked (experiments/tuning)
            return MLPClassifier(learning_rate_init=3e-3)


def score_c2st(
    classifier: ClassifierMixin,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    folds: StratifiedKFold,
) -> tuple[float, float, float]:
    """Runs C2ST as agreement.c2st does, with any classifier, and returns its AUC, its balanced
    accuracy and the CPU seconds of its fits. Both statistics come from the same fits.
    """
    features, labels = rank_draws(candidate, reference)
    # CPU time adds up all threads, so the parallel matrix products of a network count in full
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


def rank_draws(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> tuple[np.ndarray, np.ndarray]:
    """Pools the draws into the features and the labels that C2ST's classifier trains on."""
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(candidate), len(reference)])  # (s + s',)
    # the rank r of each draw among the N pooled draws, as (r - 1/2)/N
    features = (rankdata(pooled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    return features, labels


# =====================================================================================
# the scoring of a problem
# =====================================================================================


def score_null(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Scores the three unchanged chain splits by every metric, one row per metric and parameter."""
    scores = _score_splits(_split_chains(chains), parameters, PER_PARAMETER, rng)
    table = scores.set_index(['metric', 'parameter', 'split'])['score'].unstack('split')
    table.columns = list(NULLS)
    return table.reset_index()


def _split_chains(
    chains: np.ndarray,  # (4, s, p)
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Splits the four chains two against two in each of the three ways, as (candidate, reference)
    pairs, which the records keep apart.
    """
    splits = []
    for candidate_chains, reference_chains in SPLITS:
        candidate = np.concatenate(chains[list(candidate_chains)])  # (2s, p)
        reference = np.concatenate(chains[list(reference_chains)])  # (2s, p)
        splits.append((candidate, reference))
    return splits


def _score_splits(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    parameters: list[str],
    readers: Sequence[PerParameter],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Scores the candidate half of each split against its reference half, by the given metrics
    per parameter and by both statistics of every classifier.
    """
    rows = []
    for split, (candidate, reference) in enumerate(splits):
        for metric in readers:
            scores = _score_per_parameter(metric, candidate, reference)  # (p,)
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
        # the classifiers share the folds, so the folds add no noise to their paired differences
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
        for classifier in CLASSIFIERS:
            seed = int(rng.integers(2**32))
            model = build_classifier(classifier).set_params(random_state=seed)
            auc, accuracy, seconds = score_c2st(model, candidate, reference, folds)
            rows += [
                {
                    'split': split,
                    'metric': f'{classifier}_auc',
                    'parameter': None,
                    'score': auc,
                    'cpu_seconds': seconds,
                },
                {
                    'split': split,
                    'metric': f'{classifier}_accuracy',
                    'parameter': None,
                    'score': accuracy,
                    'cpu_seconds': seconds,
                },
            ]
    # the rows of a classifier name no parameter, and the column stays text to join the nulls
    return pd.DataFrame(rows).astype({'parameter': 'str'})


def _score_per_parameter(
    metric: PerParameter,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Scores each parameter by the metric, a signed metric by its size (as its null reads it)."""
    # agreement scores a batch of datasets, here a batch of one
    batch = (candidate[None], reference[None])
    match metric:
        case 'w1':
            return agreement.w1_distance(*batch)[0]  # (p,)
        case 'pit':
            return pit_distance(candidate, reference)  # (p,)
        case 'bias':
            return np.abs(agreement.bias(*batch)[0])  # (p,)
        case 'sigma_ratio':
            return np.abs(np.log(agreement.sigma_ratio(*batch)[0]))  # (p,)


def score_axis(
    chains: np.ndarray,  # (4, s, p)
    parameters: list[str],
    axis: Axis,
    sizes: Sequence[float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Scores each size of the axis by every metric, averaged over the three chain splits, with the
    CPU seconds of each classifier.
    """
    splits = _split_chains(chains)
    readers = () if axis in JOINT_AXES else PER_PARAMETER
    tables = []
    for size in sizes:
        # every metric scores the same changed draws, so each pair is compared on paired scores
        perturbed = []
        for candidate, reference in splits:
            changed = perturb(candidate, reference, axis, size, rng)  # (2s, p)
            perturbed.append((changed, reference))
        table = _score_splits(perturbed, parameters, readers, rng)
        table['size'] = size
        tables.append(table)
    scores = pd.concat(tables, ignore_index=True)
    cells = scores.groupby(['size', 'metric', 'parameter'], dropna=False, sort=False)
    table = cells[['score', 'cpu_seconds']].mean().reset_index()
    table.insert(0, 'axis', axis)
    return table


# =====================================================================================
# a task on the cluster
# =====================================================================================


def score_task(
    problems: Path,
    references: Path,
    task: int,
    axis: AxisOrNull,
    size: float | None,
    work: Path,
) -> None:
    """Scores one problem on the grid of the axis, on one size of its extension or on the null, and
    writes the table into the directory of the axis.
    """
    problem = pd.read_csv(problems)['id'][task]
    chains, parameters = read_chains(references, problem)
    # seeded from the problem, the axis and the size, so a rerun of the task gives the same table
    rng = seed_generator(f'{problem}/{axis}/{size}')
    if axis == 'null':
        table = score_null(chains, parameters, rng)
        name = f'{task}.parquet'
    elif size is None:
        table = score_axis(chains, parameters, axis, SIZES[axis], rng)
        name = f'{task}.parquet'
    else:
        table = score_axis(chains, parameters, axis, (size,), rng)
        name = f'{task}-{size}.parquet'
    table.insert(0, 'problem', problem)
    directory = work / axis
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / name)


def read_chains(references: Path, problem: str) -> tuple[np.ndarray, list[str]]:
    """Reads the four chains of global draws of the problem, and the names of its parameters."""
    # MixedBench names the directory of a problem by the first 16 hex digits of its SHA-256
    directory = references / hashlib.sha256(problem.encode()).hexdigest()[:16]
    table = pd.read_parquet(directory / 'globals.parquet').sort_values(['chain', 'draw'])
    parameters = [column for column in table.columns if column not in ('chain', 'draw')]
    chains = table[parameters].to_numpy().reshape(table['chain'].nunique(), -1, len(parameters))
    return chains, parameters  # (4, s, p)


def seed_generator(key: str) -> np.random.Generator:
    """Seeds a generator from the SHA-256 of the key."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]))


# =====================================================================================
# the table of the suite
# =====================================================================================


def collect(problems: Path, work: Path, scores: Path) -> None:
    """Joins the scores of every task (extensions included) to the nulls of its problem in one
    table, and fails on a missing task.
    """
    tasks = len(pd.read_csv(problems))
    keys = ['problem', 'metric', 'parameter']
    tables = []
    for task in range(tasks):
        null = pd.read_parquet(work / 'null' / f'{task}.parquet')
        for axis in typing.get_args(Axis):
            extension = sorted((work / axis).glob(f'{task}-*.parquet'))
            for path in [work / axis / f'{task}.parquet', *extension]:
                table = pd.read_parquet(path)
                joined = table.merge(null, how='left', on=keys, validate='many_to_one')
                if joined[list(NULLS)].isna().any(axis=None):
                    raise ValueError(f'{path} holds a score without a null')
                tables.append(joined)
    pd.concat(tables, ignore_index=True).to_parquet(scores)


# =====================================================================================
# the verdict
# =====================================================================================


def detect_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the share of parameters (in points) on which a metric detects each size of each
    axis, per problem and subgroup. A score detects a change when it exceeds the largest of its
    three null scores. Thus, the share of a classifier is 0 or 100.
    """
    detected = 100.0 * (table['score'] > table[list(NULLS)].max(axis=1))
    # the rows of a classifier name no parameter, and so no class
    classes = table['parameter'].dropna().map(classify_parameter).reindex(table.index)
    subgroups = (pd.Series('all', index=table.index), classes, _bin_rows(table))
    tables = []
    for labels in subgroups:
        keys = [
            table['problem'],
            labels.rename('subgroup'),
            table['axis'],
            table['size'],
            table['metric'],
        ]
        shares = detected.groupby(keys).mean()
        tables.append(shares.rename('share').reset_index())
    return pd.concat(tables, ignore_index=True)


def classify_parameter(name: str) -> ParameterClass:
    """Classifies a parameter by the name MixedBench gives it."""
    if name.startswith('sd[') or name == 'sigma':
        return 'sd'
    if name.startswith('cor['):
        return 'correlation'
    return 'fixed_effect'


def _bin_rows(table: pd.DataFrame) -> pd.Series:
    """Bins the problem of each row by its number of parameters."""
    p = table['problem'].map(count_parameters(table))
    return bin_problems(p)


def count_parameters(table: pd.DataFrame) -> pd.Series:
    """Counts the parameters of each problem in a table of scores, in the order of the suite."""
    return table.groupby('problem', sort=False)['parameter'].nunique()


def bin_problems(p: pd.Series) -> pd.Series:
    """Bins each problem by its number of parameters."""
    return pd.cut(p, bins=P_BINS, labels=P_LABELS).astype(str)


def name_tables(problems: pd.Index) -> pd.Index:
    """Names the table of each problem (i.e. its id without the last part), whose problems share
    their data.
    """
    return problems.str.rsplit('/', n=1).str[0]


def resample_tables(problems: pd.Index, rng: np.random.Generator) -> np.ndarray:
    """Counts how often each bootstrap resample draws each problem: as often as it draws the
    problem's table, since the problems of a table share their data.
    """
    codes, names = pd.factorize(name_tables(problems))  # (n,)
    tables = len(names)
    counts = rng.multinomial(tables, np.full(tables, 1 / tables), size=RESAMPLES)
    return counts[:, codes]  # (resamples, n)


def average_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """Averages the shares over problems into a detection rate per subgroup, axis, size and
    metric.
    """
    cells = shares.groupby(['subgroup', 'axis', 'size', 'metric'])['share'].mean()
    return cells.rename('rate').reset_index()


def extend_axes(rates: pd.DataFrame, first: str, second: str) -> list[tuple[Axis, float]]:
    """Lists the sizes a pair adds to the grid before any lead is read. An axis gains one more
    doubling at the small end if its rate in the suite, averaged over the pair, stays at or above
    10%, and at the large end if it stays at or below 90%.
    """
    rows = rates[(rates['subgroup'] == 'all') & rates['metric'].isin([first, second])]
    curves = rows.groupby(['axis', 'size'])['rate'].mean()
    sizes = []
    for axis, curve in curves.groupby(level='axis'):
        grid = SIZES[axis]
        on_grid = curve[curve.index.get_level_values('size').isin(grid)]
        if on_grid.min() >= 10:
            sizes.append((axis, _step_size(axis, grid[0], 0.5)))
        above = _step_size(axis, grid[-1], 2.0)
        if on_grid.max() <= 90 and above <= CAPS.get(axis, math.inf):
            sizes.append((axis, above))
    return sizes


def _step_size(axis: Axis, size: float, factor: float) -> float:
    """Multiplies the size by the factor (for a factor of the SD, its excess over 1)."""
    if axis in FACTORS:
        return 1 + factor * (size - 1)
    return factor * size


def read_cell(low: float, high: float) -> Verdict:
    """Reads the verdict on the first method of a pair from the interval of its lead in a cell.
    The method is better or worse once the interval clears the margin, and equivalent while the
    interval lies within it.
    """
    if low >= MARGIN:
        return 'better'
    if high <= -MARGIN:
        return 'worse'
    if low > -MARGIN and high < MARGIN:
        return 'equivalent'
    return 'inconclusive'


def compare_cells(
    shares: pd.DataFrame,
    first: str,
    second: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Computes the lead of the first metric over the second in each cell (i.e. the mean difference
    of their shares over problems, in points), with its 95% percentile bootstrap interval over
    tables and its verdict.
    """
    keys = ['subgroup', 'problem', 'axis', 'size']
    firsts = shares[shares['metric'] == first]
    seconds = shares[shares['metric'] == second]
    paired = firsts.merge(seconds, on=keys, suffixes=('_first', '_second'))
    paired['lead'] = paired['share_first'] - paired['share_second']
    rows = []
    for subgroup, block in paired.groupby('subgroup'):
        leads = block.pivot(index='problem', columns=['axis', 'size'], values='lead')  # (n, cells)
        weights = resample_tables(leads.index, rng)  # (resamples, n)
        totals = weights.sum(axis=1, keepdims=True)  # (resamples, 1)
        means = weights @ leads.to_numpy() / totals  # (resamples, cells)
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
                    'verdict': read_cell(low, high),
                }
            )
    return pd.DataFrame(rows)


def read_axis(cells: Sequence[Verdict]) -> Verdict:
    """Reads the verdict on the first method of a pair over the sizes of an axis: better at some
    size and worse at none, equivalent at every size, else inconclusive.
    """
    if 'better' in cells and 'worse' not in cells:
        return 'better'
    if 'worse' in cells and 'better' not in cells:
        return 'worse'
    if all(cell == 'equivalent' for cell in cells):
        return 'equivalent'
    return 'inconclusive'


def read_pair(shares: pd.DataFrame, first: str, second: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads the cells of a pair and its verdict per subgroup and axis, both on the first metric.
    A pair reads the grid and the extension its own rule asks for.
    """
    rates = average_shares(shares)
    extension = extend_axes(rates, first, second)
    scored = set(zip(rates['axis'], rates['size']))
    missing = [cell for cell in extension if cell not in scored]
    if missing:
        raise ValueError(f'the extension {missing} is not scored')
    cells = set(extension)
    for axis, sizes in SIZES.items():
        for size in sizes:
            cells.add((axis, size))
    pair = shares[shares['metric'].isin([first, second])]
    read = [cell in cells for cell in zip(pair['axis'], pair['size'])]
    # the bootstrap of each pair is seeded from its names, so its intervals reproduce
    compared = compare_cells(pair[read], first, second, seed_generator(f'{first}/{second}'))
    verdicts = compared.groupby(['subgroup', 'axis'])['verdict'].agg(list).map(read_axis)
    return compared, verdicts.reset_index().assign(first=first, second=second)


def check_ceiling(table: pd.DataFrame) -> pd.DataFrame:
    """Computes the median CPU seconds of each classifier per C2ST, in the suite and per bin of p,
    and whether it lies within CEILING times the cheapest. A row names a classifier by its AUC.
    """
    # both statistics of a fit carry its seconds, so the rows of the AUC count each fit once
    fits = table[table['metric'].str.endswith('_auc')]
    bins = _bin_rows(table)[fits.index]
    tables = []
    for labels in (pd.Series('all', index=fits.index), bins):
        medians = fits['cpu_seconds'].groupby([labels.rename('subgroup'), fits['metric']]).median()
        cheapest = medians.groupby(level='subgroup').transform('min')
        ceiling = medians.rename('seconds').to_frame()
        ceiling['within'] = medians <= CEILING * cheapest
        tables.append(ceiling.reset_index())
    return pd.concat(tables, ignore_index=True)


def list_wins(verdicts: pd.DataFrame, ceiling: pd.DataFrame) -> pd.DataFrame:
    """Lists the wins that count (i.e. each subgroup and axis on which a method reads better than
    its rival). A win of a classifier counts only where its CPU time lies within the ceiling.
    """
    # the verdict of a pair is on its first method, so a worse is a win of the second
    better = verdicts[verdicts['verdict'] == 'better']
    worse = verdicts[verdicts['verdict'] == 'worse']
    wins = pd.concat(
        [
            better.rename(columns={'first': 'method', 'second': 'rival'}),
            worse.rename(columns={'second': 'method', 'first': 'rival'}),
        ],
        ignore_index=True,
    )
    beyond = ceiling[~ceiling['within']]
    costly = set(zip(beyond['subgroup'], beyond['metric']))
    counted = [cell not in costly for cell in zip(wins['subgroup'], wins['method'])]
    return wins.loc[counted, ['method', 'rival', 'subgroup', 'axis']].reset_index(drop=True)


def list_best(verdicts: pd.DataFrame, ceiling: pd.DataFrame) -> pd.DataFrame:
    """Lists each subgroup and axis on which a method wins against every method it is paired
    with.
    """
    wins = list_wins(verdicts, ceiling)
    # the rivals of a method, on either side of a pair
    forward = verdicts[['first', 'second']].set_axis(['method', 'rival'], axis=1)
    backward = verdicts[['second', 'first']].set_axis(['method', 'rival'], axis=1)
    pairs = pd.concat([forward, backward]).drop_duplicates()
    rivals = pairs.groupby('method')['rival'].nunique()
    beaten = wins.groupby(['method', 'axis', 'subgroup'])['rival'].nunique().reset_index()
    best = beaten[beaten['rival'] == beaten['method'].map(rivals)]
    return best[['method', 'subgroup', 'axis']].reset_index(drop=True)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description='The forms experiment over suite 1.1.')
    steps = parser.add_subparsers(dest='step', required=True)
    score = steps.add_parser('score', help='scores one problem on one axis or on the null')
    score.add_argument('--references', type=Path, required=True,
                       help="the suite's reference directory")
    score.add_argument('--task', type=int, required=True, help="the problem's index in the list")
    score.add_argument('--axis', choices=typing.get_args(AxisOrNull), required=True,
                       help='the axis a task scores, or null for the unperturbed splits')
    score.add_argument('--size', type=float, help="one size of the axis's extension")
    gather = steps.add_parser('collect', help="joins the tasks' tables into scores.parquet")
    for step in (score, gather):
        step.add_argument('--problems', type=Path, required=True, help="the suite's problems.csv")
        step.add_argument('--work', type=Path, required=True, help="the tasks' tables")
    steps.add_parser('extend', help='prints the sizes the pairs add to the grid')
    # fmt: on
    args = parser.parse_args()
    match args.step:
        case 'score':
            if args.axis == 'null' and args.size is not None:
                score.error('the null takes no size')
            score_task(args.problems, args.references, args.task, args.axis, args.size, args.work)
        case 'collect':
            collect(args.problems, args.work, SCORES)
        case 'extend':
            rates = average_shares(detect_changes(pd.read_parquet(SCORES)))
            sizes = set()
            for first, second in PAIRS:
                sizes |= set(extend_axes(rates, first, second))
            for axis, size in sorted(sizes):
                print(axis, size)
