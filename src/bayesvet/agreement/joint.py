"""joint.py defines the C2ST which checks how closely the joint posterior of a candidate matches
that of a reference.

The classifier two-sample test (C2ST) trains a classifier to tell two samples apart
(Lopez-Paz & Oquab, 2017). If both come from the same distribution, the classifier does no
better than chance. Unlike the marginal metrics, C2ST also detects a change in the dependence
between parameters (e.g. a broken correlation). We use a random forest (RF-C2ST) or
multilayer perceptron (MLP-C2ST) as the classifier.

C2ST takes the draws of the candidate and of the reference in b datasets and fits one classifier
per dataset. The candidate's draws may carry weights (e.g. from importance sampling), which the
classifier fits on and each fold's AUC counts, and the reference's are unweighted. A parameter
whose reference draws are all NaN in a dataset is absent there and left out of its classifier.

The variant that detects each difference best (verdicts in experiments/forms):
- RF-C2ST: spread, bulk shape, tails and asymmetry, and a stuck chain
- MLP-C2ST: location, broken correlations and curved dependence
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from scipy.stats import rankdata
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from bayesvet.utils import (
    find_absent_in_draws,
    measure_mean,
    normalize_weights,
    refuse_different_shapes,
)

Classifier = Literal['forest', 'mlp']


def c2st(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
    classifier: Classifier = 'forest',
) -> np.ndarray:
    """The AUC of a classifier that tells the candidate's draws from the reference's in each
    dataset, averaged over five stratified folds. It is 0.5 for a classifier that cannot tell
    them apart (at any sample sizes) and 1 for one that always can. We use the AUC,
    as it depends less on the classifier's strength than accuracy (Bansal et al., 2026).
    Each candidate draw counts by its weight over the candidate's mean weight, in the fit and in
    each fold's AUC.

    Based on sbi's c2st (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py),
    but on ranks instead of z-scores.
    """
    refuse_different_shapes(candidate, reference)
    absent = find_absent_in_draws(reference)  # (b, p)
    # the means refuse a non-finite draw of a present parameter
    measure_mean(candidate, absent=absent)
    measure_mean(reference, absent=absent)
    normalized = normalize_weights(weights, candidate.shape[:-1])  # (b, s)
    aucs = np.empty(len(candidate))  # (b,)
    for dataset in range(len(candidate)):
        # an absent parameter's column is dropped, so a caller's padding carries no signal
        present = ~absent[dataset]  # (p,)
        aucs[dataset] = _measure_auc(
            candidate[dataset][:, present],
            reference[dataset][:, present],
            normalized[dataset],
            rng,
            classifier,
        )
    return aucs  # (b,)


def _measure_auc(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    weights: np.ndarray,  # (s,), normalized
    rng: np.random.Generator,
    classifier: Classifier,
) -> float:
    """Returns one dataset's AUC, averaged over five stratified folds."""
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    counts = [len(candidate), len(reference)]
    labels = np.repeat([0, 1], counts)  # (s + s',)
    # each draw's rank r among the N pooled draws of its parameter as (r - 1/2)/N
    features = (rankdata(pooled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    seed = int(rng.integers(2**32))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    # each candidate draw counts its weight over the candidate's mean weight, each reference draw 1
    weighted = bool(np.any(weights != weights[0]))
    if weighted:
        draw_weights = np.concatenate([weights / weights.mean(), np.ones(len(reference))])
    else:
        # equal weights count exactly 1 each, which their mean misses by roundoff
        draw_weights = np.ones(len(pooled))  # (s + s',)
    match classifier:
        case 'forest':
            # the forest draws its bootstrap by another path once it gets weights,
            # so equal weights reach it as none
            fit_weights = draw_weights if weighted else None
        case 'mlp':
            # weigh both samples alike in the MLP's loss, so the larger one does not dominate it
            sizes = np.repeat(counts, counts)  # (s + s',)
            fit_weights = draw_weights * len(pooled) / (2 * sizes)  # (s + s',)
    aucs = np.empty(folds.get_n_splits())  # (5,)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for fold, (train, test) in enumerate(folds.split(features, labels)):
            model = _build_classifier(classifier, seed)
            if fit_weights is None:
                model.fit(features[train], labels[train])
            else:
                model.fit(features[train], labels[train], sample_weight=fit_weights[train])
            probabilities = model.predict_proba(features[test])[:, 1]  # (test,)
            aucs[fold] = roc_auc_score(
                labels[test], probabilities, sample_weight=draw_weights[test]
            )
    return float(aucs.mean())


def _build_classifier(classifier: Classifier, seed: int) -> ClassifierMixin:
    """Builds the classifier with scikit-learn's defaults but for one setting each."""
    match classifier:
        case 'forest':
            return RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        case 'mlp':
            return MLPClassifier(learning_rate_init=3e-3, random_state=seed)
