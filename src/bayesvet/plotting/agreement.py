"""agreement.py defines the plot of agreement's outputs: each parameter's summaries of the
candidate against the reference's, e.g. its posterior means or standard deviations (SDs).
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet.plotting import look


def agreement(
    ax: Axes,
    candidate: np.ndarray,  # (b, p)
    reference: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
) -> None:
    """Draws each parameter's candidate values against the reference's, which a candidate in
    agreement puts on the diagonal.
    """
    look.draw_scatter(ax, reference, candidate, names)
    look.style(ax, 'Reference', 'Candidate')
    look.annotate(ax, annotations)
