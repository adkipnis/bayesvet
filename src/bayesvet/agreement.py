"""agreement.py defines how a candidate's draws are compared with a reference's draws.

Each metric takes the posterior draws of a candidate method and of a reference method,
one row per draw and one column per parameter.
The two may differ in their number of draws.
Three metrics score each posterior marginal:
- mean difference (a shift in location, normalized by reference SDs)
- sigma ratio (the ratio between the candidate and reference SDs)
- Wasserstein-1 distance or W1 (any difference in distribution, normalized by reference SDs)
The classifier two-sample test (C2ST) scores the joint posterior, with a random forest (RF-C2ST)
or a multilayer perceptron (MLP-C2ST).
Across datasets, the correlation scores whether the candidate's posterior means track the
reference's.

Each difference names the metric that detects it best as a marginal change,
then the C2ST that detects it best as a joint change (verdicts in experiments/forms):
- location: the mean difference (or W1); MLP-C2ST
- spread: the sigma ratio; RF-C2ST
- bulk shape: W1; RF-C2ST
- tails: W1; RF-C2ST
- asymmetry: W1; RF-C2ST
- broken correlations: none; MLP-C2ST
- curved dependence: none; MLP-C2ST
- stuck chain: W1; RF-C2ST
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from scipy.stats import rankdata, wasserstein_distance
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

from bayesvet import summaries

# C2ST's classifier: a random forest or a multilayer perceptron
Classifier = Literal['forest', 'mlp']

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def mean_difference(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior mean minus the reference's (normalized by reference SDs)."""
    _refuse_non_finite(candidate, reference)
    difference = candidate.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / _measure_sd(reference)  # (p,)


def sigma_ratio(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The candidate's posterior SD over the reference's."""
    _refuse_non_finite(candidate, reference)
    return _measure_sd(candidate) / _measure_sd(reference)  # (p,)


def wasserstein(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> np.ndarray:
    """The Wasserstein-1 distance per parameter (normalized by reference SDs)."""
    _refuse_non_finite(candidate, reference)
    p = reference.shape[1]
    distance = np.empty(p)  # (p,)
    for parameter in range(p):
        distance[parameter] = wasserstein_distance(candidate[:, parameter], reference[:, parameter])
    return distance / _measure_sd(reference)  # (p,)


# =====================================================================================
# the joint metric
# =====================================================================================


def c2st(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
    classifier: Classifier = 'forest',
) -> float:
    """Trains a classifier to tell the candidate's draws from the reference's and returns the area
    under its receiver operating characteristic curve (AUC), averaged over five stratified folds.
    The AUC is the chance that the classifier ranks a reference draw above a candidate draw,
    0.5 when it cannot tell them apart and 1 when it always can, at any sizes.
    The classifier is one of:
    - 'forest': scikit-learn's random forest with leaves of at least 5 draws
    - 'mlp': scikit-learn's multilayer perceptron, tuned on MixedBench's reference draws
    Unlike sbi's c2st (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py),
    it scores the AUC instead of the accuracy and uses ranks instead of z-scoring.
    A missing draw is ranked below every observed one.
    """
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    labels = np.repeat([0, 1], [len(candidate), len(reference)])  # (s + s',)
    # each draw's rank r among the N pooled draws of its parameter, ties averaged, as (r - 1/2)/N,
    # with the missing draws tied below every observed one
    filled = np.where(np.isnan(pooled), -np.inf, pooled)  # (s + s', p)
    features = (rankdata(filled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    model = _build_classifier(classifier, int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    params = {}
    if classifier != 'forest':
        # the MLP's loss weighs both samples alike at unequal sizes,
        # while the forest's AUC barely moves with the weights
        sizes = np.repeat(
            [len(candidate), len(reference)], [len(candidate), len(reference)]
        )  # (s + s',)
        params = {'sample_weight': len(pooled) / (2 * sizes)}
    # the AUC, which a weak classifier lowers less than the accuracy
    # (Bansal et al., 2026, https://arxiv.org/abs/2507.17026).
    # The MLP's cap of 200 epochs is its tuned setting, so reaching it is no failure to converge
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        scores = cross_val_score(
            model, features, labels, cv=folds, scoring='roc_auc', error_score='raise', params=params
        )
    return float(scores.mean())


def _build_classifier(classifier: Classifier, seed: int) -> ClassifierMixin:
    """The classifier C2ST trains on the ranks."""
    match classifier:
        case 'forest':
            # scikit-learn's defaults with leaves of at least 5 draws, as the tuning picked
            # (experiments/tuning)
            return RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        case 'mlp':
            # scikit-learn's defaults at the learning rate the tuning picked (experiments/tuning):
            # one layer of 100 ReLU units, trained by Adam with an L2 penalty of 1e-4 on batches of
            # min(200, n) draws, at most 200 epochs, until the training loss gains less than 1e-4
            # for 10 epochs
            return MLPClassifier(learning_rate_init=3e-3, random_state=seed)


# =====================================================================================
# the metric across datasets
# =====================================================================================


def correlation(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
) -> np.ndarray:
    """Pearson's r of the candidate's posterior means and the reference's across datasets.
    It is 1 when the candidate's means order and space the datasets as the reference's do,
    whatever their shift or scale.
    A parameter whose reference draws in a dataset are all NaN is absent there,
    and that dataset drops out of its correlation.
    """
    held = ~np.all(np.isnan(reference), axis=1)  # (b, p)
    # a failed sampler yields no score, but the draws of an absent parameter are not read
    for name, sample in (('candidate', candidate), ('reference', reference)):
        finite = np.isfinite(sample).all(axis=1)  # (b, p)
        if not np.all(finite | ~held):
            raise ValueError(f'a draw of the {name} is not finite')
    candidate_means = summaries.measure_mean(candidate)  # (b, p)
    reference_means = summaries.measure_mean(reference)  # (b, p), NaN where absent
    return summaries.correlate(candidate_means, reference_means)  # (p,)


# =====================================================================================
# helpers
# =====================================================================================


def _refuse_non_finite(candidate: np.ndarray, reference: np.ndarray) -> None:
    """Raises if a draw is NaN or infinite, since a failed sampler yields no score."""
    for name, sample in (('candidate', candidate), ('reference', reference)):
        if not np.all(np.isfinite(sample)):
            raise ValueError(f'a draw of the {name} is not finite')


def _measure_sd(sample: np.ndarray) -> np.ndarray:
    """A sample's SD per parameter, with ddof=1 as R's sd."""
    return sample.std(axis=0, ddof=1)  # (p,)
