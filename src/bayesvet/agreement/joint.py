"""joint.py defines a function to check how closely the joint posterior of a candidate matches
that of a reference.

The classifier two-sample test (C2ST) trains a classifier to tell two samples apart
(Lopez-Paz & Oquab, 2017). If both come from the same distribution, the classifier does no
better than chance.
Unlike the marginal metrics, C2ST also detects a change in the dependence between parameters
(e.g. a broken correlation).
We use a random forest (RF-C2ST) or a multilayer perceptron (MLP-C2ST) as the classifier.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from scipy.stats import rankdata
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

# C2ST's classifier: a random forest or a multilayer perceptron
Classifier = Literal['forest', 'mlp']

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
    counts = [len(candidate), len(reference)]
    labels = np.repeat([0, 1], counts)  # (s + s',)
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
        sizes = np.repeat(counts, counts)  # (s + s',)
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
