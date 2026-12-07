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

Each difference names the metric that detects it best as a marginal change,
then the C2ST that detects it best as a joint change (verdicts in experiments/forms):
- location: the mean difference (or W1); MLP-C2ST with early stopping
- spread: the sigma ratio; RF-C2ST
- bulk shape: W1; RF-C2ST
- tails: W1; RF-C2ST
- asymmetry: W1; RF-C2ST
- broken correlations: none; MLP-C2ST up to five parameters, else RF-C2ST
- curved dependence: none; MLP-C2ST up to five parameters, else RF-C2ST
- stuck chain: W1; RF-C2ST
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.stats import rankdata, wasserstein_distance
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

# C2ST's classifier: a random forest, or a multilayer perceptron with or without early stopping
Classifier = Literal['forest', 'mlp', 'mlp_early']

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
    - 'forest': scikit-learn's random forest with its defaults
    - 'mlp': sbibm 1.1.0's multilayer perceptron, trained until its training loss stalls
    - 'mlp_early': BayesFlow 2.1.1's multilayer perceptron, stopped once its accuracy on held-out
      training draws stalls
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
    model = _build_classifier(classifier, pooled.shape[1], int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    params = {}
    if classifier != 'forest':
        # an MLP's loss and early stopping weigh both samples alike, since at unequal sizes
        # a majority guess would stop its training; the forest's fully grown trees need no weights
        sizes = np.repeat(
            [len(candidate), len(reference)], [len(candidate), len(reference)]
        )  # (s + s',)
        params = {'sample_weight': len(pooled) / (2 * sizes)}
    # the AUC, which a weak classifier lowers less than the accuracy
    # (Bansal et al., 2026, https://arxiv.org/abs/2507.17026)
    scores = cross_val_score(
        model, features, labels, cv=folds, scoring='roc_auc', error_score='raise', params=params
    )
    return float(scores.mean())


def _build_classifier(classifier: Classifier, p: int, seed: int) -> ClassifierMixin:
    """The classifier C2ST trains on the ranks of p parameters."""
    match classifier:
        case 'forest':
            # scikit-learn's defaults
            return RandomForestClassifier(random_state=seed)
        case 'mlp':
            # two layers of ten ReLU units per parameter, trained until the training loss stalls
            # sbibm 1.1.0 (https://github.com/sbi-benchmark/sbibm/blob/v1.1.0/sbibm/metrics/c2st.py)
            width = 10 * p
            return MLPClassifier(
                activation='relu',
                hidden_layer_sizes=(width, width),
                max_iter=10_000,
                solver='adam',
                random_state=seed,
            )
        case 'mlp_early':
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
                random_state=seed,
            )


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
