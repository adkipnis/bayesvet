"""c2st.py stores two samples and the C2ST that TabDGP's fidelity.c2st returns on them,
which agreement.c2st must return too.

It runs once, in the environment of TabDGP's commit 24adc6b:
    uv run --project <tabdgp> --extra fidelity python tests/fixtures/c2st.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tabdgp import fidelity

# the samples' generator, and the one C2ST draws the forest's and the folds' seeds from.
# at this sample seed, each slip of C2ST's recipe that was tried moves the statistic
# (the seeds' order, the scoring, the folds, the labels, the forest's size, z-scores, raw values,
# ties broken or at their lowest rank, r/N, a missing value at 0 or above every value)
SAMPLE_SEED = 5
C2ST_SEED = 1


def drawSamples(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """200 draws and 120 reference draws of 3 standard normal parameters, the reference's first
    shifted by 1.5 SDs, so C2ST lands near 0.7 and not at either end.
    Values are rounded to one decimal, so ties are common,
    and a fifth of the first parameter is missing, so where a missing value is ranked matters.
    """
    draws = rng.standard_normal((200, 3)).round(1)  # (s, p)
    reference = (rng.standard_normal((120, 3)) + np.array([1.5, 0.0, 0.0])).round(1)  # (s', p)
    draws[rng.random(200) < 0.2, 0] = np.nan
    reference[rng.random(120) < 0.2, 0] = np.nan
    return draws, reference


if __name__ == '__main__':
    draws, reference = drawSamples(np.random.default_rng(SAMPLE_SEED))
    comparison = fidelity.c2st(draws, reference, np.random.default_rng(C2ST_SEED), permutations=0)
    np.savez(
        Path(__file__).with_suffix('.npz'),
        draws=draws,
        reference=reference,
        seed=C2ST_SEED,
        statistic=comparison.statistic,
    )
