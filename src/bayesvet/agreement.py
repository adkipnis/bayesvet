"""agreement.py defines how a method's draws are compared with a reference's draws.

Each metric takes the method's draws (s, p) and the reference's (s', p), where s and s' may differ.

pipeline:
---------
draws (s, p) and a reference (s', p)
-> the difference of their means in reference SDs     meanDifference
"""

from __future__ import annotations

import numpy as np

# =====================================================================================
# the metrics per parameter
# =====================================================================================


def meanDifference(draws: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The method's posterior mean minus the reference's, in reference SDs."""
    difference = draws.mean(axis=0) - reference.mean(axis=0)  # (p,)
    return difference / reference.std(axis=0, ddof=1)  # (p,)
