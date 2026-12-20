"""The seams of correctness's plots: what `sbc`, `coverage` and `recovery` draw on the Axes they
are given, read back from its lines, bands and point sets.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.axes import Axes

from bayesvet import correctness, plotting, prediction


def _build_bands() -> correctness.Bands:
    """The bands of four parameters' ranks from 99 draws: parameters 0 and 1 in 50 datasets,
    parameter 2 in 30 and parameter 3 in none, as a padded batch holds them.
    """
    ranks = np.random.default_rng(0).integers(0, 100, (50, 4)) / 99  # (b, p)
    ranks[30:, 2] = np.nan
    ranks[:, 3] = np.nan
    return correctness.simultaneous_bands(ranks, 99, np.random.default_rng(1))


def _read_edges(ax: Axes) -> list[np.ndarray]:
    """The distinct vertices of each band drawn, sorted, so the polygon's order drops out."""
    return [np.unique(band.get_paths()[0].vertices, axis=0) for band in ax.collections]


def _build_edges(bands: correctness.Bands, parameter: int, shift: np.ndarray) -> np.ndarray:
    """The distinct points of one parameter's lower and upper edges, less the shift, sorted."""
    lower = np.column_stack([bands.grid, bands.lower[:, parameter] - shift])
    upper = np.column_stack([bands.grid, bands.upper[:, parameter] - shift])
    return np.unique(np.concatenate([lower, upper]), axis=0)


def _read_lines(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each labeled line, by its label; the diagonal has none."""
    lines = {}
    for line in ax.get_lines():
        label = line.get_label()
        if not label.startswith('_'):
            lines[label] = line.get_xydata()
    return lines


DIFFERENCE = [
    pytest.param(True, id='the difference from the grid'),
    pytest.param(False, id='the ECDF'),
]


@pytest.mark.parametrize('difference', DIFFERENCE)
def test_sbc_draws_one_band_per_distinct_count_on_the_edges_of_the_bands(
    ax: Axes, difference: bool
) -> None:
    """Parameters 0 and 1 share the band of 50 datasets, parameter 2 has the wider band of 30,
    and the absent parameter 3 has none.
    """
    bands = _build_bands()
    plotting.sbc(ax, bands, difference=difference)
    shift = bands.grid if difference else np.zeros_like(bands.grid)
    drawn = _read_edges(ax)
    assert len(drawn) == 2
    np.testing.assert_allclose(drawn[0], _build_edges(bands, 0, shift))
    np.testing.assert_allclose(drawn[1], _build_edges(bands, 2, shift))


@pytest.mark.parametrize('difference', DIFFERENCE)
def test_sbc_draws_the_ecdf_of_each_present_parameter_and_leaves_out_the_absent_one(
    ax: Axes, difference: bool
) -> None:
    bands = _build_bands()
    plotting.sbc(ax, bands, difference=difference)
    shift = bands.grid if difference else np.zeros_like(bands.grid)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1', '2']
    for parameter, points in enumerate(lines.values()):
        expected = np.column_stack([bands.grid, bands.ecdf[:, parameter] - shift])
        np.testing.assert_allclose(points, expected)


LEVELS = np.array([0.5, 0.8, 0.9, 0.95])  # (l,)


def test_coverage_draws_each_present_parameter_against_the_levels(ax: Axes) -> None:
    ranks = np.random.default_rng(2).random((40, 3))  # (b, p)
    ranks[:, 1] = np.nan
    shares = correctness.coverage(ranks, LEVELS)  # (l, p)
    plotting.coverage(ax, shares, LEVELS)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '2']
    np.testing.assert_allclose(lines['0'], np.column_stack([LEVELS, shares[:, 0]]))
    np.testing.assert_allclose(lines['2'], np.column_stack([LEVELS, shares[:, 2]]))


def test_coverage_draws_predictions_coverage_transposed_one_line_per_dataset(ax: Axes) -> None:
    """Prediction reads coverage per dataset off its outcomes' PITs, so a line is a dataset."""
    pit = np.random.default_rng(3).random((3, 25))  # (b, n)
    shares = prediction.coverage(pit, LEVELS)  # (b, l)
    plotting.coverage(ax, shares.T, LEVELS)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1', '2']
    for dataset, points in enumerate(lines.values()):
        np.testing.assert_allclose(points, np.column_stack([LEVELS, shares[dataset]]))


def _read_points(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each point set, by its label."""
    return {points.get_label(): np.asarray(points.get_offsets()) for points in ax.collections}


def _build_recovery() -> tuple[np.ndarray, np.ndarray]:
    """Estimates and ground truths of three parameters in four datasets. Parameter 1 lacks its
    estimate in dataset 0 and its ground truth in dataset 2, and parameter 2 is absent from every
    dataset.
    """
    rng = np.random.default_rng(4)
    ground_truth = rng.normal(size=(4, 3))  # (b, p)
    estimates = ground_truth + rng.normal(scale=0.1, size=(4, 3))  # (b, p)
    estimates[0, 1] = np.nan
    ground_truth[2, 1] = np.nan
    estimates[:, 2] = np.nan
    ground_truth[:, 2] = np.nan
    return estimates, ground_truth


def test_recovery_draws_each_parameters_complete_pairs_and_leaves_out_the_rest(ax: Axes) -> None:
    estimates, ground_truth = _build_recovery()
    plotting.recovery(ax, estimates, ground_truth)
    points = _read_points(ax)
    assert list(points) == ['0', '1']
    expected = np.column_stack([ground_truth[:, 0], estimates[:, 0]])
    np.testing.assert_array_equal(points['0'], expected)
    expected = np.column_stack([ground_truth[[1, 3], 1], estimates[[1, 3], 1]])
    np.testing.assert_array_equal(points['1'], expected)


def test_recovery_rasterizes_its_points(ax: Axes) -> None:
    """One vector path per point would bloat the PDF of a batch of many datasets."""
    plotting.recovery(ax, *_build_recovery())
    assert all(points.get_rasterized() for points in ax.collections)
