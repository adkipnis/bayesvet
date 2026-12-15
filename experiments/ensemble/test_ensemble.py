"""Tests the seams of the ensemble run: the vote and its members, the setup lock, the pairing check
and the outcome. Run by hand from the repo root:

    uv run --group experiments pytest experiments/ensemble
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold

# ensemble.py, tuning.py and forms.py are scripts, not package modules
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / 'tuning'))
sys.path.insert(0, str(Path(__file__).parents[1] / 'forms'))

import ensemble
import forms
import tuning

# =====================================================================================
# the vote and its members
# =====================================================================================

# the tuning's picks, which the ensemble takes as its members
MEMBERS: dict[tuning.Kind, tuning.Classifier] = {
    'forest': tuning.Forest(leaf=5),
    'mlp': tuning.Network('fixed', 1, 'scikit_learn', learning_rate=3e-3),
}


def _draw_trial() -> tuning.Trial:
    """One C2ST of 200 vs. 200 draws of two parameters, the candidate shifted by half an SD."""
    rng = np.random.default_rng(0)
    candidate = rng.standard_normal((200, 2)) + 0.5  # (s, p)
    reference = rng.standard_normal((200, 2))  # (s', p)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    return tuning.Trial({'problem': 'a'}, 'a/key', candidate, reference, folds)


def test_the_ensemble_scores_the_soft_vote_of_its_members() -> None:
    """The run reads three AUCs off one pair of fits, so its ensemble must be the one that
    scikit-learn's soft VotingClassifier fits on the same folds with the same seeds.
    """
    trial = _draw_trial()
    rows = ensemble.score_trial(MEMBERS, trial)
    members = [(kind, trial.build(member)) for kind, member in MEMBERS.items()]
    vote = VotingClassifier(members, voting='soft')
    auc, _, _ = forms.score_c2st(vote, trial.candidate, trial.reference, trial.folds)
    scored = {row['classifier']: row['auc'] for row in rows}
    assert scored['ensemble'] == auc


def _draw_chains() -> np.ndarray:
    """Four chains of 50 draws of two correlated parameters."""
    normal = np.random.default_rng(0).standard_normal((4, 50, 2))  # (4, s, p)
    return np.stack([normal[..., 0], normal[..., 0] + normal[..., 1]], axis=-1)  # (4, s, p)


# the names of the two parameters, a fixed effect and the residual SD
PARAMETERS = ['beta[1]', 'sigma']

# the labels and the AUC of a C2ST, which the run and the tuning share
COLUMNS = ['round', 'axis', 'size', 'split', 'auc']


def test_the_members_score_the_tunings_aucs_on_its_draws_folds_and_seeds() -> None:
    """The verdicts read the run's own forest and MLP rows, so each must be the tuning's row of
    the same C2ST, which forms.score_c2st scored. Two small forests stand in for the members, on
    the timing arm's three C2STs, so the test runs in a second.
    """
    members = {'forest': tuning.Forest(trees=1), 'mlp': tuning.Forest(trees=2)}
    table = ensemble.score_problem(_draw_chains(), PARAMETERS, 'a', 'timing', members)
    for kind, member in members.items():
        expected = tuning.score_problem(_draw_chains(), PARAMETERS, 'a', 'timing', [member])
        scored = table.loc[table['classifier'] == kind, COLUMNS].reset_index(drop=True)
        assert scored.equals(expected[COLUMNS])


# =====================================================================================
# the setup lock
# =====================================================================================

# the tuning's picks per fold
PICK = {'forest': 'forest-leaf_5', 'mlp': 'scikit_learn-fixed-1-rate0.003'}
PICKS = {'0': PICK, '1': PICK, 'all': PICK}

# the setups a task refuses once the first is recorded: the hash of the tuning's setup and its picks
CHANGES = [
    pytest.param('changed', PICKS, id="the tuning's setup (e.g. its folds or sizes)"),
    pytest.param(
        'tuning',
        {**PICKS, '0': {'forest': 'forest', 'mlp': 'sbi-fixed-1'}},
        id="the tuning's picks",
    ),
]


@pytest.mark.parametrize(('key', 'picks'), CHANGES)
def test_a_task_refuses_a_setup_other_than_the_recorded_one(
    tmp_path: Path, key: str, picks: dict[str, dict[str, str]]
) -> None:
    path = tmp_path / 'setup.json'
    tuning.lock_setup(ensemble.describe_setup('tuning', PICKS), path)
    with pytest.raises(ValueError, match='setup'):
        tuning.lock_setup(ensemble.describe_setup(key, picks), path)


# =====================================================================================
# the outcome
# =====================================================================================

# the verdicts on the ensemble against each member per subgroup and axis, and the outcome
OUTCOMES = [
    pytest.param(
        {
            'forest': [
                ('all', 'permute', 'better'),
                ('all', 'shrink', 'better'),
                ('all', 'skew', 'worse'),
            ]
        },
        'default',
        id='the ensemble wins two axes against the forest and loses one',
    ),
    pytest.param(
        {
            'forest': [('all', 'permute', 'better'), ('all', 'skew', 'worse')],
            'mlp': [('all', 'permute', 'better')],
        },
        'option',
        id='a tie with the forest keeps it, and the ensemble beats both members on permute',
    ),
    pytest.param(
        {
            'forest': [('all', 'permute', 'better'), ('all', 'skew', 'worse')],
            'mlp': [('all', 'shrink', 'better'), ('p_2_5', 'permute', 'better')],
        },
        'dropped',
        id='the ensemble beats both members on permute in a bin of p alone',
    ),
]


@pytest.mark.parametrize(('cells', 'outcome'), OUTCOMES)
def test_the_outcome_follows_the_ensembles_wins_in_the_suite(
    cells: dict[str, list[tuple[str, str, str]]], outcome: str
) -> None:
    tables = []
    for member, rows in cells.items():
        table = pd.DataFrame(rows, columns=['subgroup', 'axis', 'verdict'])
        tables.append(table.assign(first='ensemble', second=member))
    verdicts = pd.concat(tables, ignore_index=True)
    # every classifier lies within the ceiling, so every win counts
    speeds = pd.DataFrame(
        {'subgroup': 'all', 'metric': ['forest', 'mlp', 'ensemble'], 'within': True}
    )
    assert ensemble.read_outcome(verdicts, speeds) == outcome


# =====================================================================================
# the pairing check
# =====================================================================================


def _tabulate_c2sts(classifier: str, null: float, permuted: float) -> pd.DataFrame:
    """The three null C2STs of a problem at one AUC, and permute at one size on three splits at
    another.
    """
    rows = []
    for axis, size, auc in (('null', float('nan'), null), ('permute', 0.5, permuted)):
        for split in range(3):
            rows.append(
                {
                    'problem': 'lme4/a/0',
                    'p': 3,
                    'classifier': classifier,
                    'round': 'nulls' if axis == 'null' else 'changes',
                    'axis': axis,
                    'size': size,
                    'split': split,
                    'auc': auc,
                }
            )
    return pd.DataFrame(rows)


def test_the_pairing_check_counts_the_rows_that_moved_and_the_detections_that_flipped() -> None:
    """A fit may move with the node it runs on, so the check counts what moved without failing.
    The run's forest moves one AUC a little and still detects permute. Its MLP drops permute's
    three AUCs below its nulls, so it no longer detects it. The ensemble has no row in the tuning.
    """
    out_of_fold = pd.concat([_tabulate_c2sts('forest', 0.5, 0.6), _tabulate_c2sts('mlp', 0.5, 0.6)])
    forest = _tabulate_c2sts('forest', 0.5, 0.6)
    forest.loc[3, 'auc'] = 0.61
    table = pd.concat(
        [forest, _tabulate_c2sts('mlp', 0.5, 0.45), _tabulate_c2sts('ensemble', 0.5, 0.6)]
    )
    pairing = ensemble.check_pairing(table, out_of_fold)
    assert pairing[['differ', 'flipped']].to_dict('index') == {
        'forest': {'differ': 1, 'flipped': 0},
        'mlp': {'differ': 3, 'flipped': 1},
    }
