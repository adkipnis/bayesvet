"""Tests the measures of a scale's upper tail. Run by hand from the repo root:

uv run --group experiments pytest experiments/forms/test_tails.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))  # tails.py is a script, not a package module

import tails


def test_every_measure_reads_the_log_sd_of_a_lognormal_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coefficient of variation of σ² also reads its own log_sd, twice that of σ.

    The scale stands behind a fixed effect and a correlation, which are both left out.
    """
    noise = np.random.default_rng(1).standard_normal((4, 100_000, 3))  # (4, s, 3)
    chains = np.dstack([noise[..., 0], np.tanh(noise[..., 1]), np.exp(0.4 * noise[..., 2])])
    parameters = ['x', 'cor[x,z|g]', 'sigma']
    monkeypatch.setattr(tails, 'read_chains', lambda references, problem: (chains, parameters))
    rows = pd.DataFrame(tails._read_problem_tails(Path(), 'a problem'))
    assert rows['parameter'].tolist() == ['sigma']
    measures = ['log_sd', 'upper_log_sd', 'cv_log_sd', 'cv_log_sd_square']
    assert rows.loc[0, measures].tolist() == pytest.approx([0.4, 0.4, 0.4, 0.8], rel=0.02)
