"""The seam of agreement's plot: what `agreement` draws on the Axes it is given, read back from its
point sets and axes.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet import plotting


def test_agreement_draws_each_parameters_candidate_against_its_reference(ax: Axes) -> None:
    """Parameter 1 lacks the candidate's value in dataset 2, so its pair is left out."""
    rng = np.random.default_rng(6)
    reference = rng.normal(size=(3, 2))  # (b, p)
    candidate = reference + rng.normal(scale=0.1, size=(3, 2))  # (b, p)
    candidate[2, 1] = np.nan
    plotting.agreement(ax, candidate, reference)
    first, second = ax.collections
    expected = np.column_stack([reference[:, 0], candidate[:, 0]])
    np.testing.assert_array_equal(first.get_offsets(), expected)
    expected = np.column_stack([reference[:2, 1], candidate[:2, 1]])
    np.testing.assert_array_equal(second.get_offsets(), expected)


def test_agreement_names_the_reference_and_the_candidate_on_its_axes(ax: Axes) -> None:
    """A reader never mistakes it for recovery's scatter against the ground truth."""
    plotting.agreement(ax, np.zeros((2, 1)), np.ones((2, 1)))
    assert ax.get_xlabel() == 'Reference'
    assert ax.get_ylabel() == 'Candidate'


def test_agreement_on_a_log_scale_writes_its_ticks_as_decimals(ax: Axes) -> None:
    """Posterior SDs span orders of magnitude, where a constant sigma ratio is a parallel offset."""
    sds = np.array([[0.02], [0.3]])  # (b, p)
    plotting.agreement(ax, sds / 2, sds, log=True)
    assert (ax.get_xscale(), ax.get_yscale()) == ('log', 'log')
    ax.figure.draw_without_rendering()
    labels = [label.get_text() for label in ax.get_xticklabels() if label.get_text()]
    assert '0.05' in labels
