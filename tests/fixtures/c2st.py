"""c2st.py stores two samples and the AUC that the forms experiment's forest and the tuning's
pick score on them, which agreement.c2st must return too.

It runs once, from the repository root at commit bb212b0:
    uv run --group experiments python tests/fixtures/c2st.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

# forms.py and tuning.py are scripts beside their experiments, not package modules
sys.path.insert(0, str(Path(__file__).parents[2] / 'experiments' / 'forms'))
sys.path.insert(0, str(Path(__file__).parents[2] / 'experiments' / 'tuning'))

import forms  # noqa: E402
import tuning  # noqa: E402

# the samples' generator, and the one C2ST draws the classifier's and the folds' seeds from
SAMPLE_SEED = 5
C2ST_SEED = 1

# agreement.c2st's name for the forest and for the tuning's pick
NAMES = {'forest': 'forest', 'scikit_learn-fixed-1-rate0.003': 'mlp'}


def draw_samples(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """500 draws each of a candidate and a reference on 3 standard normal parameters,
    the reference's first shifted by 0.5 SDs, so each classifier's AUC lands between 0.5 and 1.
    The sizes are equal, as the experiment's halves of two chains each.
    Values are rounded to one decimal, so ties are common.
    """
    candidate = rng.standard_normal((500, 3)).round(1)  # (s, p)
    reference = (rng.standard_normal((500, 3)) + np.array([0.5, 0.0, 0.0])).round(1)  # (s', p)
    return candidate, reference


def score_auc(
    classifier: tuning.Classifier,
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
) -> float:
    """The AUC of the forms experiment's classifier test,
    with the classifier's seed and then the folds' drawn as agreement.c2st draws them.
    """
    rng = np.random.default_rng(C2ST_SEED)
    model = classifier.build(candidate.shape[1], int(rng.integers(2**32)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(2**32)))
    auc, _, _ = forms.score_c2st(model, candidate, reference, folds)
    return auc


if __name__ == '__main__':
    candidate, reference = draw_samples(np.random.default_rng(SAMPLE_SEED))
    aucs = {}
    for classifier, name in NAMES.items():
        aucs[name] = score_auc(tuning.find_classifier(classifier), candidate, reference)
    np.savez(
        Path(__file__).with_suffix('.npz'),
        candidate=candidate,
        reference=reference,
        seed=C2ST_SEED,
        **aucs,
    )
