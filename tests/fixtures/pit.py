"""pit.py stores the PIT distances that the forms experiment's `pit_distance` scores on the stored
posteriors and on C2ST's stored samples, which agreement.pit_distance must return halved, since
the forms experiment's PIT distance is twice the area.

It runs once, from the repository root at commit 757f312:
    uv run --group experiments python tests/fixtures/pit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# forms.py is a script beside its experiment, not a package module
sys.path.insert(0, str(Path(__file__).parents[2] / 'experiments' / 'forms'))

import forms  # noqa: E402

FIXTURES = Path(__file__).parent


def score_datasets(
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
) -> np.ndarray:
    """The forms experiment's PIT distance of each dataset, NaN where a parameter is absent."""
    distances = np.stack([forms.pit_distance(*pair) for pair in zip(candidate, reference)])
    absent = np.isnan(reference).all(axis=1)  # (b, p)
    return np.where(absent, np.nan, distances)  # (b, p)


if __name__ == '__main__':
    stored = np.load(FIXTURES / 'stored.npz')
    samples = np.load(FIXTURES / 'c2st.npz')
    np.savez(
        Path(__file__).with_suffix('.npz'),
        posteriors=score_datasets(stored['draws'], stored['reference']),
        samples=score_datasets(samples['candidate'][None], samples['reference'][None]),
    )
