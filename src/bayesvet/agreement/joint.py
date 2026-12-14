"""joint.py defines the C2ST which checks how closely the joint posterior of a candidate matches
that of a reference.

The classifier two-sample test (C2ST) trains a classifier to tell two samples apart
(Lopez-Paz & Oquab, 2017). If both come from the same distribution, the classifier does no
better than chance. Unlike the marginal metrics, C2ST also detects a change in the dependence
between parameters (e.g. a broken correlation). We use a random forest (RF-C2ST) or
multilayer perceptron (MLP-C2ST) as the classifier.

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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

Classifier = Literal['forest', 'mlp']


def c2st(
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    rng: np.random.Generator,
    classifier: Classifier = 'forest',
) -> float:
    """The AUC of a classifier that tells the candidate's draws from the reference's,
    averaged over five stratified folds. It is 0.5 for a classifier that cannot tell
    them apart (at any sample sizes) and 1 for one that always can. We use the AUC,
    as it depends less on the classifier's strength than accuracy (Bansal et al., 2026).
    A missing draw is ranked below every observed one.

    C2ST = 1/5 Σ_k 1/(n_c n_r) Σ_{x∈R_k} Σ_{y∈C_k} ([q(x) > q(y)] + [q(x) = q(y)]/2), with C_k and
    R_k the candidate's and the reference's draws held out in fold k, n_c and n_r their counts and
    q(x) the probability that draw x is the reference's, by the classifier trained on the other
    folds.

    Based on sbi's c2st (https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py),
    but on ranks instead of z-scores.
    """
    pooled = np.concatenate([candidate, reference])  # (s + s', p)
    counts = [len(candidate), len(reference)]
    labels = np.repeat([0, 1], counts)  # (s + s',)
    # each draw's rank r among the N pooled draws of its parameter as (r - 1/2)/N
    filled = np.where(np.isnan(pooled), -np.inf, pooled)  # (s + s', p)
    features = (rankdata(filled, axis=0) - 0.5) / len(pooled)  # (s + s', p)
    model = _build_classifier(classifier, int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    params = {}
    # weigh both samples alike in the MLP's loss, so the larger one does not dominate it
    if classifier != 'forest':
        sizes = np.repeat(counts, counts)  # (s + s',)
        params = {'sample_weight': len(pooled) / (2 * sizes)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        scores = cross_val_score(
            model, features, labels, cv=folds, scoring='roc_auc', error_score='raise', params=params
        )
    return float(scores.mean())


def _build_classifier(classifier: Classifier, seed: int) -> ClassifierMixin:
    """Builds the classifier with scikit-learn's defaults but for one setting each."""
    match classifier:
        case 'forest':
            return RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        case 'mlp':
            return MLPClassifier(learning_rate_init=3e-3, random_state=seed)
