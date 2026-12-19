"""The exact-weights check: C2ST scores a candidate of a wider proposal with exact importance
weights as chance, over seeds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesvet.agreement import joint

pytestmark = pytest.mark.slow

CLASSIFIERS = [
    pytest.param('forest', id='RF'),
    pytest.param('mlp', id='MLP'),
]

SEEDS = range(20)
DRAWS = 1000

# the reference is π = N(0, I) and the proposal q = N(0, 4I) in two dimensions, whose weights π/q
# leave a Kish effective sample size (ESS) of s/E_q[(π/q)²] = 7/16 · s
ESS = 7 / 16 * DRAWS
# the null AUC's SD is √((s + s' + 1)/(12 · s · s')) (Mann & Whitney, 1947), with the ESS for s
SD = math.sqrt((1 / ESS + 1 / DRAWS) / 12)
# 4 standard errors of the mean over the seeds
BAR = 4 * SD / math.sqrt(len(SEEDS))


def _draw_samples(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A candidate of the proposal with its exact weights π/q, and a reference of π."""
    candidate = 2.0 * rng.standard_normal((1, DRAWS, 2))  # (b, s, p)
    reference = rng.standard_normal((1, DRAWS, 2))  # (b, s', p)
    # π/q = 4 exp(-3|x|²/8), at most 4
    weights = 4 * np.exp(-3 / 8 * np.sum(candidate**2, axis=-1))  # (b, s)
    return candidate, reference, weights


def _score(seed: int, classifier: joint.Classifier, weighted: bool) -> float:
    """C2ST of one seed's samples, with the candidate's weights or without them."""
    rng = np.random.default_rng(seed)
    candidate, reference, weights = _draw_samples(rng)
    if not weighted:
        weights = None
    return float(joint.c2st(candidate, reference, rng, weights, classifier)[0])


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_an_exactly_weighted_candidate_scores_a_c2st_of_half(classifier: joint.Classifier) -> None:
    """The weights reach the fit and each fold's AUC, so the classifier sees the candidate as the
    reference. If they reached only one, or the wrong draws after the folds' shuffle, the mean
    over the seeds would leave the bar of about 0.015.
    """
    aucs = []
    for seed in SEEDS:
        aucs += [_score(seed, classifier, weighted=True)]
    assert abs(np.mean(aucs) - 0.5) <= BAR


@pytest.mark.parametrize('classifier', CLASSIFIERS)
def test_the_proposals_draws_without_weights_score_well_above_half(
    classifier: joint.Classifier,
) -> None:
    """|x|² is exponential with mean 8 under the proposal and 2 under the reference, so a classifier
    of the radius scores an AUC of 8/(8 + 2) = 0.8. Thus the exact candidate's 0.5 comes from its
    weights, not from a classifier too weak to see the proposal.
    """
    aucs = []
    for seed in range(3):
        aucs += [_score(seed, classifier, weighted=False)]
    assert np.mean(aucs) > 0.6
