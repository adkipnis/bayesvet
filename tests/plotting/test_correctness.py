"""The seams of correctness's plots: what each `_from_scores` variant plots on the Axes it is given,
read back from its lines, bands and point sets.
Each plot visualizes the panel's scores of the draws through its `_from_scores` variant, weighted
or not, and an absent value as if it were left out.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex

from bayesvet import correctness, plotting, prediction, summaries


def _read_lines(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each labeled line, by its label; the diagonal has none."""
    lines = {}
    for line in ax.get_lines():
        label = line.get_label()
        if not label.startswith('_'):
            lines[label] = line.get_xydata()
    return lines


def _build_posteriors() -> tuple[np.ndarray, np.ndarray]:
    """The draws of three parameters in 30 datasets, 40 draws each, around their ground truth."""
    rng = np.random.default_rng(10)
    ground_truth = rng.normal(size=(30, 3))  # (b, p)
    draws = ground_truth[:, None] + rng.normal(size=(30, 40, 3))  # (b, s, p)
    return draws, ground_truth


WEIGHTS = [
    pytest.param(None, id='unweighted'),
    pytest.param(np.random.default_rng(11).exponential(size=(30, 40)), id='weighted'),
]


NAMES = ['α', 'β', 'σ']

COLORS = ['black', 'firebrick', 'goldenrod']


# =====================================================================================
# simulation-based calibration
# =====================================================================================


DELTA = [
    pytest.param(True, id='the difference from the grid'),
    pytest.param(False, id='the ECDF'),
]


def _build_bands() -> correctness.Bands:
    """The bands of four parameters' ranks from 99 draws: parameters 0 and 1 in 50 datasets,
    parameter 2 in 30 and parameter 3 in none, as a padded batch holds them.
    """
    ranks = np.random.default_rng(0).integers(0, 100, (50, 4)) / 99  # (b, p)
    ranks[30:, 2] = np.nan
    ranks[:, 3] = np.nan
    return correctness.simultaneous_bands(ranks, 99, np.random.default_rng(1))


def _read_edges(ax: Axes) -> list[np.ndarray]:
    """The distinct vertices of each band plotted, sorted, so the polygon's order drops out."""
    return [np.unique(band.get_paths()[0].vertices, axis=0) for band in ax.collections]


def _build_edges(bands: correctness.Bands, parameter: int, shift: np.ndarray) -> np.ndarray:
    """The distinct points of one parameter's lower and upper edges, less the shift, sorted."""
    lower = np.column_stack([bands.grid, bands.lower[:, parameter] - shift])
    upper = np.column_stack([bands.grid, bands.upper[:, parameter] - shift])
    return np.unique(np.concatenate([lower, upper]), axis=0)


@pytest.mark.parametrize('delta', DELTA)
def test_posterior_pit_from_scores_plots_each_present_ecdf_in_one_band_per_distinct_count(
    ax: Axes, delta: bool
) -> None:
    """Parameters 0 and 1 share the band of 50 datasets, parameter 2 has the wider band of 30,
    and the absent parameter 3 has neither band nor ECDF.
    """
    bands = _build_bands()
    plotting.posterior_pit_from_scores(ax, bands, delta=delta)
    shift = bands.grid if delta else np.zeros_like(bands.grid)
    plotted = _read_edges(ax)
    assert len(plotted) == 2
    np.testing.assert_allclose(plotted[0], _build_edges(bands, 0, shift))
    np.testing.assert_allclose(plotted[1], _build_edges(bands, 2, shift))
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1', '2']
    for parameter, points in enumerate(lines.values()):
        expected = np.column_stack([bands.grid, bands.ecdf[:, parameter] - shift])
        np.testing.assert_allclose(points, expected)


@pytest.fixture(scope='module')
def grouped_bands() -> correctness.Bands:
    """The bands of five parameters' ranks from 99 draws, occurring in 512, 512, 256, 128 and 100
    datasets, as a cell that stacks fixed and random effects holds them, simulated once for the
    tests that read them.
    """
    ranks = np.random.default_rng(3).integers(0, 100, (512, 5)) / 99  # (b, p)
    ranks[256:, 2] = np.nan
    ranks[128:, 3] = np.nan
    ranks[100:, 4] = np.nan
    return correctness.simultaneous_bands(ranks, 99, np.random.default_rng(4))


def _read_band_legend(ax: Axes) -> list[tuple[str, str]]:
    """Each band's label in the legend with its color, without its alpha."""
    legend = []
    for handle, label in zip(*ax.get_legend_handles_labels()):
        if isinstance(handle, PolyCollection):
            legend += [(label, to_hex(handle.get_facecolor()[0], keep_alpha=False))]
    return legend


def test_posterior_pit_from_scores_plots_the_widest_band_of_each_label_in_its_color(
    ax: Axes, grouped_bands: correctness.Bands
) -> None:
    """The four fixed effects share the band of the one in the fewest datasets, which is wide
    enough for each of them, and the random effect keeps its own.
    """
    labels = ['fixed', 'fixed', 'fixed', 'fixed', 'random']
    plotting.posterior_pit_from_scores(ax, grouped_bands, band_labels=labels)
    plotted = _read_edges(ax)
    assert len(plotted) == 2
    np.testing.assert_allclose(plotted[0], _build_edges(grouped_bands, 3, grouped_bands.grid))
    np.testing.assert_allclose(plotted[1], _build_edges(grouped_bands, 4, grouped_bands.grid))
    assert _read_band_legend(ax) == [('fixed', to_hex('gray')), ('random', to_hex('steelblue'))]


THREE_LABELS = ['global', 'global', 'local', 'noise', 'noise']


def test_posterior_pit_from_scores_asks_for_band_colors_for_a_third_label(
    ax: Axes, grouped_bands: correctness.Bands
) -> None:
    """Two bands never share a color silently, and the caller decides whether a third band
    crowds the cell.
    """
    with pytest.raises(ValueError, match='band_colors'):
        plotting.posterior_pit_from_scores(ax, grouped_bands, band_labels=THREE_LABELS)


def test_posterior_pit_from_scores_colors_each_band_label_by_the_band_colors_given(
    ax: Axes, grouped_bands: correctness.Bands
) -> None:
    band_colors = ['gray', 'steelblue', 'goldenrod']
    plotting.posterior_pit_from_scores(
        ax, grouped_bands, band_labels=THREE_LABELS, band_colors=band_colors
    )
    expected = [
        (label, to_hex(color)) for label, color in zip(['global', 'local', 'noise'], band_colors)
    ]
    assert _read_band_legend(ax) == expected


def test_posterior_pit_from_scores_colors_unlabeled_bands_by_the_first_band_color(
    ax: Axes, grouped_bands: correctness.Bands
) -> None:
    """The first band color is that of every unlabeled band, as gray is by default."""
    plotting.posterior_pit_from_scores(ax, grouped_bands, band_colors=['firebrick'])
    colors = {to_hex(band.get_facecolor()[0], keep_alpha=False) for band in ax.collections}
    assert colors == {to_hex('firebrick')}


def test_posterior_pit_leaves_out_the_band_of_an_absent_label_whose_color_stays_reserved(
    ax: Axes,
) -> None:
    """A label would change its color between the cells of a grid if absent labels didn't count."""
    draws, ground_truth = _build_posteriors()
    ground_truth[:, 0] = np.nan
    labels = ['location', 'scale', 'scale']
    plotting.posterior_pit(ax, draws, ground_truth, np.random.default_rng(12), band_labels=labels)
    assert _read_band_legend(ax) == [('scale', to_hex('steelblue'))]


@pytest.mark.parametrize('weights', WEIGHTS)
def test_posterior_pit_plots_its_scores_through_posterior_pit_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    """The bands at 90%, which a plot that ignored its level would plot at 95%."""
    draws, ground_truth = _build_posteriors()
    rng = np.random.default_rng(12)
    labels = ['location', 'location', 'scale']
    band_colors = ['gray', 'goldenrod']
    plotting.posterior_pit(
        ax, draws, ground_truth, rng, weights, NAMES, COLORS, labels, band_colors, level=0.9
    )
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    bands = correctness.simultaneous_bands(ranks, 40, np.random.default_rng(12), 0.9)
    annotations = {'PCE': float(np.mean(correctness.probabilistic_calibration_error(ranks)))}
    plotting.posterior_pit_from_scores(
        expected_ax, bands, NAMES, COLORS, labels, band_colors, annotations
    )
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# coverage
# =====================================================================================


LEVELS = np.array([0.5, 0.8, 0.9, 0.95])  # (levels,)


def test_coverage_from_scores_plots_each_present_parameter_against_the_levels(ax: Axes) -> None:
    ranks = np.random.default_rng(2).random((40, 3))  # (b, p)
    ranks[:, 1] = np.nan
    shares = correctness.coverage(ranks, LEVELS)  # (levels, p)
    plotting.coverage_from_scores(ax, shares, LEVELS)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '2']
    np.testing.assert_allclose(lines['0'], np.column_stack([LEVELS, shares[:, 0]]))
    np.testing.assert_allclose(lines['2'], np.column_stack([LEVELS, shares[:, 2]]))


def test_coverage_from_scores_plots_predictions_coverage_transposed_one_line_per_dataset(
    ax: Axes,
) -> None:
    """Prediction reads coverage per dataset off its outcomes' PITs, so a line is a dataset."""
    pit = np.random.default_rng(3).random((3, 25))  # (b, n)
    shares = prediction.coverage(pit, LEVELS)  # (b, levels)
    plotting.coverage_from_scores(ax, shares.T, LEVELS)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1', '2']
    for dataset, points in enumerate(lines.values()):
        np.testing.assert_allclose(points, np.column_stack([LEVELS, shares[dataset]]))


def test_coverage_from_scores_names_its_axes_without_the_coverage_its_title_names(
    ax: Axes,
) -> None:
    """A grid's column title names the coverage (e.g. posterior coverage), which the axis labels
    would repeat.
    """
    plotting.coverage_from_scores(ax, np.tile(LEVELS[:, None], (1, 2)), LEVELS)
    assert ax.get_xlabel() == 'Nominal'
    assert ax.get_ylabel() == 'Empirical'


def test_coverage_from_scores_ticks_the_levels_every_tenth_as_decimals(ax: Axes) -> None:
    """A small cell's automatic ticks fall to every 0.2, too coarse for levels from 0.5 to 0.99.
    Decimals keep the scale of the SBC plot's ranks and of the coverage errors in the box.
    """
    ax.figure.set_size_inches(3, 3)
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = correctness.coverage(np.random.default_rng(2).random((40, 3)), levels)  # (levels, p)
    plotting.coverage_from_scores(ax, shares, levels)
    np.testing.assert_allclose(np.diff(ax.get_xticks()), 0.1)
    ax.figure.draw_without_rendering()
    labels = [label.get_text() for label in ax.get_xticklabels() + ax.get_yticklabels()]
    assert '0.8' in labels
    assert not [label for label in labels if '%' in label]


@pytest.mark.parametrize('weights', WEIGHTS)
def test_posterior_coverage_plots_its_scores_through_coverage_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    draws, ground_truth = _build_posteriors()
    plotting.posterior_coverage(ax, draws, ground_truth, weights, NAMES, COLORS)
    ranks = correctness.fractional_ranks(draws, ground_truth, weights)  # (b, p)
    annotations = {
        'ECE': float(np.mean(correctness.coverage_error(ranks))),
        'EACE': float(np.mean(correctness.absolute_coverage_error(ranks))),
    }
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = correctness.coverage(ranks, levels)  # (levels, p)
    plotting.coverage_from_scores(expected_ax, shares, levels, NAMES, COLORS, annotations)
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# recovery
# =====================================================================================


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


def test_recovery_from_scores_plots_the_raw_complete_pairs_unless_standardized_and_leaves_out_the_rest(
    ax: Axes,
) -> None:
    estimates, ground_truth = _build_recovery()
    plotting.recovery_from_scores(ax, estimates, ground_truth)
    points = _read_points(ax)
    assert list(points) == ['0', '1']
    expected = np.column_stack([ground_truth[:, 0], estimates[:, 0]])
    np.testing.assert_array_equal(points['0'], expected)
    expected = np.column_stack([ground_truth[[1, 3], 1], estimates[[1, 3], 1]])
    np.testing.assert_array_equal(points['1'], expected)


def test_recovery_from_scores_plots_each_parameter_in_its_ground_truths_sds(ax: Axes) -> None:
    """Parameters on different scales (e.g. a slope and a noise SD) read on one, the NRMSE's unit.
    Parameter 0's ground truth has mean 2 and SD 1, and parameter 1, occurring in one dataset, has
    no SD and is left out.
    """
    ground_truth = np.array([[1.0, np.nan], [2.0, 5.0], [3.0, np.nan], [np.nan, np.nan]])  # (b, p)
    estimates = np.array([[1.5, np.nan], [2.0, 6.0], [2.5, np.nan], [7.0, np.nan]])  # (b, p)
    plotting.recovery_from_scores(ax, estimates, ground_truth, standardize=True)
    points = _read_points(ax)
    assert list(points) == ['0']
    np.testing.assert_allclose(points['0'], [[-1, -0.5], [0, 0], [1, 0.5]])


def test_recovery_from_scores_ticks_both_axes_alike(ax: Axes) -> None:
    """Points read against the diagonal, whose axes share their limits but not their length or
    the room their tick labels take, and so would pick different ticks.
    """
    ax.figure.set_size_inches(4, 4)
    rng = np.random.default_rng(5)
    ground_truth = rng.normal(size=(200, 3))  # (b, p)
    estimates = ground_truth + rng.normal(scale=0.3, size=(200, 3))  # (b, p)
    plotting.recovery_from_scores(ax, estimates, ground_truth)
    ax.figure.draw_without_rendering()
    np.testing.assert_allclose(ax.get_xticks(), ax.get_yticks())


def test_recovery_from_scores_rasterizes_its_points(ax: Axes) -> None:
    """One vector path per point would bloat the PDF of a batch of many datasets."""
    plotting.recovery_from_scores(ax, *_build_recovery())
    assert all(points.get_rasterized() for points in ax.collections)


STANDARDIZE = [
    pytest.param(True, id='standardized'),
    pytest.param(False, id='raw'),
]


@pytest.mark.parametrize('standardize', STANDARDIZE)
@pytest.mark.parametrize('weights', WEIGHTS)
def test_recovery_plots_its_scores_through_recovery_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
    standardize: bool,
) -> None:
    draws, ground_truth = _build_posteriors()
    plotting.recovery(ax, draws, ground_truth, weights, NAMES, COLORS, standardize)
    annotations = {
        'r': float(np.mean(correctness.correlation(draws, ground_truth, weights))),
        'NRMSE': float(np.mean(correctness.nrmse(draws, ground_truth, weights))),
    }
    means = summaries.measure_mean(draws, weights)  # (b, p)
    plotting.recovery_from_scores(
        expected_ax, means, ground_truth, NAMES, COLORS, annotations, standardize
    )
    assert_same_plot(ax, expected_ax)


def _measure_distances(ax: Axes) -> np.ndarray:
    """The root mean square vertical distance of each parameter's points from the diagonal."""
    distances = []
    for points in _read_points(ax).values():
        distances += [np.sqrt(np.mean((points[:, 1] - points[:, 0]) ** 2))]
    return np.array(distances)  # (p,)


@pytest.mark.parametrize('weights', WEIGHTS)
def test_recovery_puts_each_parameters_points_its_nrmse_from_the_diagonal(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """The plot shows the score its box writes, as the marginal's shaded area is its W1."""
    draws, ground_truth = _build_posteriors()
    plotting.recovery(ax, draws, ground_truth, weights, standardize=True)
    nrmse = correctness.nrmse(draws, ground_truth, weights)  # (p,)
    np.testing.assert_allclose(_measure_distances(ax), nrmse)


# =====================================================================================
# every plot
# =====================================================================================


def _plot_posterior_pit(ax: Axes, draws: np.ndarray, ground_truth: np.ndarray) -> None:
    plotting.posterior_pit(ax, draws, ground_truth, np.random.default_rng(12))


@pytest.mark.parametrize(
    'plot',
    [
        pytest.param(_plot_posterior_pit, id='posterior PIT'),
        pytest.param(plotting.posterior_coverage, id='posterior coverage'),
        pytest.param(plotting.recovery, id='recovery'),
    ],
)
def test_a_plot_visualizes_a_parameter_absent_from_every_dataset_as_if_it_were_left_out(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    plot: Callable[..., None],
) -> None:
    """A padded batch marks the parameter by a NaN ground truth, and the scores averaged over the
    parameters leave it out.
    """
    draws, ground_truth = _build_posteriors()
    padded_draws = np.concatenate([draws, np.full((30, 40, 1), np.nan)], axis=2)  # (b, s, p + 1)
    padded_truth = np.concatenate([ground_truth, np.full((30, 1), np.nan)], axis=1)  # (b, p + 1)
    plot(ax, padded_draws, padded_truth)
    plot(expected_ax, draws, ground_truth)
    assert_same_plot(ax, expected_ax)
