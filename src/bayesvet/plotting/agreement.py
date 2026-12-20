"""agreement.py defines the plot of agreement's outputs: each parameter's summaries of the
candidate against the reference's, e.g. its posterior means or standard deviations (SDs).
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from bayesvet.plotting import look


def agreement(
    ax: Axes,
    candidate: np.ndarray,  # (b, p)
    reference: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    log: bool = False,
) -> None:
    """Draws each parameter's candidate values against the reference's, which a candidate in
    agreement puts on the diagonal, on log scales if `log=True` (e.g. for posterior SDs).
    """
    look.draw_scatter(ax, reference, candidate, names)
    if log:
        # a constant ratio becomes a parallel offset, and the ticks at 1, 2 and 5 times a power of
        # ten are written as decimals, since the default labels overlap within a decade or two
        ax.set_xscale('log')
        ax.set_yscale('log')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(StrMethodFormatter('{x:g}'))
            axis.set_minor_formatter(NullFormatter())
    look.style(ax, 'Reference', 'Candidate')
    look.annotate(ax, annotations)
