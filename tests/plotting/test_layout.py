"""The seams of the layout: the grid that `comparison` returns and the legend that `legend`
draws beside it.
"""

from __future__ import annotations

import numpy as np

from bayesvet import plotting

METHODS = ['NUTS', 'ADVI']
KINDS = ['Coverage', 'SBC', 'Recovery']


def test_comparison_titles_the_columns_by_kind_and_labels_the_rows_by_method() -> None:
    figure, axes = plotting.comparison(METHODS, KINDS)
    assert axes.shape == (2, 3)
    assert [ax.get_title() for ax in axes[0]] == KINDS
    assert [ax.get_title() for ax in axes[1]] == ['', '', '']
    assert [row.get_supylabel() for row in figure.subfigs] == METHODS


def test_legend_holds_each_label_of_the_grid_once() -> None:
    """Both methods draw the same parameters, and the second leaves parameter 1 out as absent."""
    levels = np.array([0.5, 0.9])  # (l,)
    figure, axes = plotting.comparison(METHODS, ['Coverage'])
    full = np.tile(levels[:, None], (1, 3))  # (l, p)
    partial = full.copy()
    partial[:, 1] = np.nan
    plotting.coverage(axes[0, 0], full, levels, names=['α', 'β', 'σ'])
    plotting.coverage(axes[1, 0], partial, levels, names=['α', 'β', 'σ'])
    plotting.legend(figure)
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ['α', 'β', 'σ']
