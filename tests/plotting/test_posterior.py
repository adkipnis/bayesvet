"""The seams of the plots of one posterior: the lines and the box of `posterior_density`, and the
regions, points and marks of `posterior_pairs`, read back from the Axes they are given.
Both plot the draws as they are weighted, and an absent parameter as if it were left out.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import same_color, to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.path import Path

from bayesvet import plotting, summaries, utils


def _read_lines(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each labeled line, by its label; the ground truth's has none."""
    lines = {}
    for line in ax.get_lines():
        label = line.get_label()
        if not label.startswith('_'):
            lines[label] = line.get_xydata()
    return lines


NAMES = ['α', 'β', 'σ']


# =====================================================================================
# posterior density
# =====================================================================================


def _build_density() -> tuple[np.ndarray, np.ndarray]:
    """One parameter's 400 posterior draws around 1 with SD 0.5, and 400 draws of its N(0, 2²)
    prior.
    """
    rng = np.random.default_rng(14)
    draws = rng.normal(1.0, 0.5, size=(400, 1))  # (s, p)
    prior = rng.normal(0.0, 2.0, size=(400, 1))  # (s, p)
    return draws, prior


DENSITY_WEIGHTS = [
    pytest.param(None, id='unweighted'),
    pytest.param(np.random.default_rng(15).exponential(size=400), id='weighted'),
]


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_density_writes_the_contraction_of_its_draws_against_the_unweighted_prior(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """The weights belong to the posterior's draws, so the prior's variance is that of its draws."""
    draws, prior = _build_density()
    plotting.posterior_density([ax], draws, prior, weights=weights)
    prior_variances = prior.var(axis=0, ddof=1)  # (p,)
    contraction = summaries.measure_contraction(draws, prior_variances, weights)  # (p,)
    (box,) = ax.texts
    assert box.get_text() == f'contr. = {contraction[0]:.3f}'


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_density_caps_a_wide_prior_at_12_posterior_sds_and_shows_the_ground_truth(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """On a vague prior's range, the posterior would shrink to a spike too thin to see, so the
    x-range spans the prior only within the cap, while its line spans all its draws. A ground truth
    beyond the cap still shows, as a line at its value.
    """
    draws, _ = _build_density()
    prior = np.random.default_rng(16).normal(0.0, 1000.0, size=(400, 1))  # (s, p)
    means, sds = summaries.measure_moments(draws, weights)  # (p,), (p,)
    mean = means[0]
    sd = sds[0]
    ground_truth = mean + 20 * sd
    plotting.posterior_density([ax], draws, prior, np.array([ground_truth]), weights)
    np.testing.assert_allclose(ax.dataLim.intervalx, [mean - 12 * sd, ground_truth])
    ends = _read_lines(ax)['Prior'][[0, -1], 0]
    np.testing.assert_allclose(ends, [prior.min(), prior.max()])
    (truth_line,) = [line for line in ax.get_lines() if line.get_label().startswith('_')]
    np.testing.assert_allclose(truth_line.get_xdata(), [ground_truth, ground_truth])


def test_posterior_density_resolves_a_wide_prior_around_the_posterior(ax: Axes) -> None:
    """An evenly spaced grid over a prior 2,000 times wider than the posterior would leave hardly
    any of its points around the posterior.
    """
    draws, _ = _build_density()
    prior = np.random.default_rng(16).normal(0.0, 1000.0, size=(400, 1))  # (s, p)
    plotting.posterior_density([ax], draws, prior)
    positions = _read_lines(ax)['Prior'][:, 0]  # (g,)
    near = np.abs(positions - draws.mean()) <= 12 * draws.std(ddof=1)  # (g,)
    assert np.count_nonzero(near) > 100


def _measure_reach(draws: np.ndarray) -> float:
    """3 bandwidths of the KDE of one parameter's draws, by Scott's rule."""
    return 3 * draws.size ** (-1 / 5) * draws.std(ddof=1)


def _read_line_ends(ax: Axes) -> np.ndarray:
    return _read_lines(ax)['Posterior'][[0, -1], 0]


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_density_plots_both_lines_at_the_same_x_values_across_all_draws(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """A posterior's line that stops before its prior's looks cut off."""
    draws, prior = _build_density()
    plotting.posterior_density([ax], draws, prior, weights=weights)
    lines = _read_lines(ax)
    np.testing.assert_array_equal(lines['Posterior'][:, 0], lines['Prior'][:, 0])
    np.testing.assert_allclose(_read_line_ends(ax), [prior.min(), prior.max()])


def test_posterior_density_stays_high_at_a_bound_that_the_priors_draws_show(ax: Axes) -> None:
    """The prior's draws show the support, so a scale near 0 gets no density below them and no dip
    at 0.
    """
    rng = np.random.default_rng(20)
    draws = np.abs(rng.normal(0.0, 1.0, size=(400, 1)))  # (s, p)
    prior = np.abs(rng.normal(0.0, 5.0, size=(400, 1)))  # (s, p)
    plotting.posterior_density([ax], draws, prior)
    lowest = min(draws.min(), prior.min())
    np.testing.assert_allclose(_read_line_ends(ax), [lowest, prior.max()])
    heights = _read_lines(ax)['Posterior'][:, 1]  # (g,)
    assert heights[0] > 0.9 * heights.max()


def test_posterior_density_ends_the_line_at_the_outermost_draws_without_a_prior(ax: Axes) -> None:
    """Nothing shows the support, so the line claims no density beyond the draws."""
    draws, _ = _build_density()
    plotting.posterior_density([ax], draws)
    np.testing.assert_allclose(_read_line_ends(ax), [draws.min(), draws.max()])


def test_posterior_density_reaches_every_draw_of_a_posterior_beyond_the_prior(ax: Axes) -> None:
    """A prior in conflict with the data may have no draw within the cap. The x-range still leaves
    room for the posterior to thin out toward the prior, but it stops at the outermost draw on the
    far side.
    """
    draws, prior = _build_density()
    plotting.posterior_density([ax], draws, prior - 100)
    reach = _measure_reach(draws[:, 0])
    np.testing.assert_allclose(ax.dataLim.intervalx, [draws.min() - reach, draws.max()])
    np.testing.assert_allclose(_read_line_ends(ax), [prior.min() - 100, draws.max()])


def test_posterior_density_plots_the_posterior_in_dark_green_over_the_prior_in_gray_on_one_y_axis(
    ax: Axes,
) -> None:
    """The posterior keeps the marginal's dark green, and both lines are labeled for `legend`.
    A second y-axis would scale each density to its own height, and a narrow posterior would no
    longer read as a spike over a flat prior.
    """
    plotting.posterior_density([ax], *_build_density())
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert same_color(lines['Posterior'].get_color(), 'darkgreen')
    assert same_color(lines['Prior'].get_color(), 'darkgray')
    assert ax.figure.axes == [ax]


def test_posterior_density_without_a_prior_plots_the_posterior_alone_without_a_box(
    ax: Axes,
) -> None:
    """A real dataset may come without prior draws, and the contraction needs them. The line ends
    above 0 then, so the y-axis must still start at 0.
    """
    draws, _ = _build_density()
    plotting.posterior_density([ax], draws)
    assert list(_read_lines(ax)) == ['Posterior']
    assert not ax.texts
    assert ax.dataLim.y0 == 0.0


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_density_plots_the_kde_of_the_weighted_draws(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """An importance-weighted posterior is plotted as it scores."""
    draws, prior = _build_density()
    plotting.posterior_density([ax], draws, prior, weights=weights)
    posterior = _read_lines(ax)['Posterior']
    expected = utils.compute_kde(draws[:, 0], posterior[:, 0], weights)  # (g,)
    np.testing.assert_allclose(posterior[:, 1], expected)


def _build_densities() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One dataset's 400 posterior draws of 3 parameters, as many draws of their priors, wider
    for each later parameter, and their ground truth.
    """
    rng = np.random.default_rng(19)
    draws = rng.normal([1.0, -1.0, 0.0], [0.5, 0.2, 0.1], size=(400, 3))  # (s, p)
    prior = rng.normal(0.0, [1.0, 2.0, 4.0], size=(400, 3))  # (s, p)
    ground_truth = np.array([1.2, -0.9, 0.1])  # (p,)
    return draws, prior, ground_truth


def test_posterior_density_plots_each_parameter_in_its_own_axes_as_a_one_cell_row_does(
    create_axes: Callable[[int], list[Axes]],
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """A caller fills one row of a grid in one call, one cell per parameter."""
    draws, prior, ground_truth = _build_densities()
    axes = create_axes(3)
    plotting.posterior_density(axes, draws, prior, ground_truth)
    for j, ax in enumerate(axes):
        expected = create_axes(1)
        plotting.posterior_density(expected, draws[:, [j]], prior[:, [j]], ground_truth[[j]])
        assert_same_plot(ax, expected[0])


def test_posterior_density_leaves_the_axes_of_an_absent_parameter_empty(
    create_axes: Callable[[int], list[Axes]],
) -> None:
    """A padded dataset marks a parameter it lacks by NaN draws, and its prior and ground truth may
    hold anything.
    """
    draws, prior, ground_truth = _build_densities()
    draws[:, 1] = np.nan
    ground_truth[1] = np.nan
    axes = create_axes(3)
    plotting.posterior_density(axes, draws, prior, ground_truth)
    assert not axes[1].get_lines()
    assert not axes[1].texts
    assert list(_read_lines(axes[2])) == ['Prior', 'Posterior']


def _measure_heights(ax: Axes) -> tuple[float, float]:
    """The highest density and the bottom of the box of scores, as shares of the cell's height."""
    renderer = ax.figure.canvas.get_renderer()
    (box,) = [text for text in ax.texts if text.get_bbox_patch() is not None]
    corners = box.get_bbox_patch().get_window_extent(renderer)
    bottom = ax.transAxes.inverted().transform(corners)[0, 1]
    peak = max(points[:, 1].max() for points in _read_lines(ax).values())
    low, high = ax.get_ylim()
    return (peak - low) / (high - low), bottom


def test_posterior_density_keeps_a_spike_below_the_box_and_both_whole_lines_in_a_grid() -> None:
    """A spike under a vague prior reaches the top of its cell, where the box would hide it. The
    spike's cell is filled first, so that a wider posterior filled after it cannot take back the
    room above the spike. The spike's cap ends inside the wider posterior's x-range, where both
    lines would end abruptly.
    """
    rng = np.random.default_rng(17)
    prior = rng.normal(0.0, 1.0, size=(400, 1))  # (s, p)
    figure, axes = plotting.comparison(['Spike', 'Wide'], ['Posterior density'])
    plotting.posterior_density(axes[0], rng.normal(0.0, 0.01, size=(400, 1)), prior)
    plotting.posterior_density(axes[1], rng.normal(0.0, 0.5, size=(400, 1)), prior)
    figure.draw_without_rendering()
    for ax in axes[:, 0]:
        peak, bottom = _measure_heights(ax)
        assert peak < bottom
        for points in _read_lines(ax).values():
            np.testing.assert_allclose(points[[0, -1], 0], [prior.min(), prior.max()])


# =====================================================================================
# posterior pairs
# =====================================================================================


def _plot_pairs(draws: np.ndarray, *inputs: np.ndarray | None, **options: object) -> np.ndarray:
    """The filled grid of a posterior's pairs."""
    _, axes = plotting.pair_grid(draws)
    plotting.posterior_pairs(axes, draws, *inputs, **options)
    return axes


def _find_density(ax: Axes) -> Axes:
    """The Axes over a diagonal cell that holds its densities on a y-axis of their own."""
    spec = ax.get_subplotspec()
    (density,) = [
        other for other in ax.figure.axes if other is not ax and other.get_subplotspec() == spec
    ]
    return density


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_pairs_shows_the_lines_and_the_box_of_posterior_density_on_the_diagonal(
    create_axes: Callable[[int], list[Axes]], weights: np.ndarray | None
) -> None:
    """A reader finds each parameter's density plot again in the pair plot."""
    draws, prior, ground_truth = _build_densities()
    axes = _plot_pairs(draws, prior, ground_truth, weights)
    expected_axes = create_axes(3)
    plotting.posterior_density(expected_axes, draws, prior, ground_truth, weights)
    for ax, expected in zip(np.diag(axes), expected_axes):
        density = _find_density(ax)
        lines = _read_lines(density)
        assert list(lines) == ['Prior', 'Posterior']
        for label, points in _read_lines(expected).items():
            np.testing.assert_allclose(lines[label], points)
        assert density.texts[0].get_text() == expected.texts[0].get_text()


def test_posterior_pairs_scales_the_densities_to_a_cell_that_keeps_its_rows_y_axis() -> None:
    """The row's ticks stand on the left column, so its cell on the diagonal must not show the
    density's scale. The peak still ends below the box.
    """
    axes = _plot_pairs(*_build_densities())
    axes[0, 0].figure.draw_without_rendering()
    for ax in np.diag(axes):
        np.testing.assert_allclose(ax.get_ylim(), ax.get_xlim())
        density = _find_density(ax)
        assert not density.axison
        peak, bottom = _measure_heights(density)
        assert 0.7 < peak < bottom


def test_posterior_pairs_without_scores_or_a_prior_leaves_out_the_box() -> None:
    draws, prior, _ = _build_densities()
    for axes in (_plot_pairs(draws), _plot_pairs(draws, prior, show_scores=False)):
        assert not any(_find_density(ax).texts for ax in np.diag(axes))


def test_posterior_pairs_spans_each_posterior_rather_than_its_prior() -> None:
    """The priors are up to 40 times wider than the posteriors and would shrink the pairs to dots.
    A posterior gets 3 bandwidths beside its outermost draws to thin out, but only as far as either
    has draws. A ground truth far from the posterior still shows, on either side.
    """
    draws, prior, ground_truth = _build_densities()
    ground_truth[1] = 1.0
    ground_truth[2] = -1.0
    axes = _plot_pairs(draws, prior, ground_truth)
    for j in range(3):
        reach = _measure_reach(draws[:, j])
        both = np.concatenate([draws[:, j], prior[:, j]])
        lowest = max(draws[:, j].min() - reach, both.min())
        highest = min(draws[:, j].max() + reach, both.max())
        lowest = min(lowest, ground_truth[j])
        highest = max(highest, ground_truth[j])
        margin = 0.05 * (highest - lowest)
        for limits in (axes[2, j].get_xlim(), axes[0, j].get_xlim(), axes[j, 0].get_ylim()):
            np.testing.assert_allclose(limits, [lowest - margin, highest + margin])


def _find_regions(ax: Axes) -> QuadContourSet:
    (regions,) = [found for found in ax.collections if isinstance(found, QuadContourSet)]
    return regions


def _measure_shares(ax: Axes, samples: np.ndarray) -> tuple[float, float]:
    """The shares of the samples (samples, 2) that the inner region and both regions hold."""
    inside = []
    for path in _find_regions(ax).get_paths():
        # a sample in a hole of the outer region lies inside two polygons
        polygons = [Path(polygon).contains_points(samples) for polygon in path.to_polygons()]
        inside += [np.sum(polygons, axis=0) % 2 == 1]
    outer, inner = inside
    return float(np.mean(inner)), float(np.mean(inner | outer))


@pytest.mark.parametrize(
    'scale', [pytest.param(1.0, id='unweighted'), pytest.param(1.5, id='weighted from a wider one')]
)
def test_posterior_pairs_regions_hold_50_and_95_percent_of_fresh_samples(scale: float) -> None:
    """The draws come from a normal distribution `scale` times wider than the target, and their
    importance weights make up for it. The KDE smooths the target, which widens both regions a bit.
    The two SDs differ, so that swapped parameters would show.
    """
    rng = np.random.default_rng(21)
    covariance = np.array([[1.0, 1.2], [1.2, 4.0]])
    normals = rng.standard_normal((2000, 2))
    draws = scale * normals @ np.linalg.cholesky(covariance).T  # (s, p)
    weights = None
    if scale != 1:
        weights = np.exp((1 - scale**2) * np.sum(normals**2, axis=1) / 2)  # (s,)
    axes = _plot_pairs(draws, weights=weights)
    samples = rng.multivariate_normal(np.zeros(2), covariance, size=20_000)
    shares = _measure_shares(axes[1, 0], samples)
    np.testing.assert_allclose(shares, [0.5, 0.95], atol=0.05)


def test_posterior_pairs_regions_reach_a_bound_at_which_the_draws_pile_up() -> None:
    """The line on the diagonal stays high at the bound, so a region that shrinks away from it would
    contradict the line.
    """
    rng = np.random.default_rng(22)
    draws = np.column_stack([np.abs(rng.normal(size=1000)), rng.normal(size=1000)])  # (s, p)
    prior = np.column_stack([np.abs(rng.normal(size=1000)), rng.normal(size=1000)]) * 5  # (s, p)
    axes = _plot_pairs(draws, prior)
    _, inner = _find_regions(axes[1, 0]).get_paths()
    lowest = _read_line_ends(_find_density(axes[0, 0]))[0]
    assert inner.vertices[:, 0].min() == pytest.approx(lowest)


def test_posterior_pairs_plots_draws_with_tails_too_heavy_for_the_grid() -> None:
    """The outermost draws stretch the grid until a single point holds more than 95% of the density,
    so both regions start at the same height.
    """
    draws = np.random.default_rng(2).lognormal(0.0, 3.0, size=(4000, 2))  # (s, p)
    axes = _plot_pairs(draws)
    assert len(_find_regions(axes[1, 0]).get_paths()) == 2


def test_posterior_pairs_fills_the_regions_below_the_diagonal_in_the_posteriors_green() -> None:
    """The inner region is the darker one."""
    axes = _plot_pairs(*_build_densities())
    for i, j in np.ndindex(axes.shape):
        filled = [found for found in axes[i, j].collections if isinstance(found, QuadContourSet)]
        assert len(filled) == (i > j)
    outer, inner = _find_regions(axes[2, 1]).get_facecolor()
    assert same_color(outer[:3], 'darkgreen')
    assert same_color(inner[:3], 'darkgreen')
    assert outer[3] < inner[3]


def _find_points(ax: Axes) -> list[PathCollection]:
    """The point sets of a cell: the draws, then the ground truth."""
    return [found for found in ax.collections if isinstance(found, PathCollection)]


@pytest.mark.parametrize('weights', DENSITY_WEIGHTS)
def test_posterior_pairs_plots_the_draws_above_the_diagonal_with_areas_proportional_to_the_weights(
    weights: np.ndarray | None,
) -> None:
    """The mean area is that of unweighted points, so that both cells carry as much green. The
    points stay vectors, since matplotlib holds an image of the whole figure for each rasterized
    cell until a PDF is written (3 GB for 6 parameters).
    """
    draws, _, _ = _build_densities()
    axes = _plot_pairs(draws, weights=weights)
    unweighted_axes = _plot_pairs(draws)
    shares = np.ones(400) if weights is None else weights / weights.mean()  # (s,)
    for i, j in np.ndindex(axes.shape):
        assert len(_find_points(axes[i, j])) == (i < j)
        if i < j:
            (points,) = _find_points(axes[i, j])
            (unweighted,) = _find_points(unweighted_axes[i, j])
            np.testing.assert_allclose(points.get_offsets(), draws[:, [j, i]])
            areas = np.broadcast_to(points.get_sizes(), 400)
            np.testing.assert_allclose(areas, shares * unweighted.get_sizes()[0])
            assert same_color(points.get_facecolor()[0, :3], 'darkgreen')
            assert not points.get_rasterized()


def test_posterior_pairs_marks_the_ground_truth_by_an_x_off_the_diagonal_and_a_line_on_it() -> None:
    """The X shows whether the posterior holds both values jointly. Its white edge sets it off from
    the regions and the points, on which it lies. Both marks share one color.
    """
    draws, prior, ground_truth = _build_densities()
    axes = _plot_pairs(draws, prior, ground_truth)
    for i, j in np.ndindex(axes.shape):
        if i == j:
            assert not _find_points(axes[j, j])
            (truth_line,) = [
                line
                for line in _find_density(axes[j, j]).get_lines()
                if line.get_label().startswith('_')
            ]
            np.testing.assert_allclose(truth_line.get_xdata(), ground_truth[j])
            assert same_color(to_rgba(truth_line.get_color(), truth_line.get_alpha()), 'dimgray')
        else:
            marker = _find_points(axes[i, j])[-1]
            np.testing.assert_allclose(marker.get_offsets(), [ground_truth[[j, i]]])
            assert same_color(marker.get_facecolor()[0], 'dimgray')
            assert same_color(marker.get_edgecolor()[0], 'white')
            assert marker.get_zorder() > max(
                other.get_zorder() for other in axes[i, j].collections if other is not marker
            )


@pytest.mark.parametrize(
    'names, expected',
    [pytest.param(NAMES, NAMES, id='names'), pytest.param(None, ['0', '1', '2'], id='indices')],
)
def test_posterior_pairs_labels_the_left_column_and_the_bottom_row_only(
    names: list[str] | None, expected: list[str]
) -> None:
    """Inner labels would repeat the outer ones and take room from the cells."""
    axes = _plot_pairs(*_build_densities(), names=names)
    axes[0, 0].figure.draw_without_rendering()
    x_labels = [[ax.get_xlabel() for ax in row] for row in axes]
    y_labels = [[ax.get_ylabel() for ax in row] for row in axes]
    assert x_labels == [['', '', ''], ['', '', ''], expected]
    assert y_labels == [[name, '', ''] for name in expected]
    for i, j in np.ndindex(axes.shape):
        ax = axes[i, j]
        assert any(tick.get_visible() for tick in ax.get_xticklabels()) == (i == 2)
        assert any(tick.get_visible() for tick in ax.get_yticklabels()) == (j == 0)


def test_posterior_pairs_ticks_a_parameter_alike_on_its_row_and_its_column() -> None:
    axes = _plot_pairs(*_build_densities())
    for j in range(3):
        np.testing.assert_allclose(axes[j, 0].get_yticks(), axes[2, j].get_xticks())


@pytest.mark.parametrize(
    'absent', [pytest.param(1, id='in the middle'), pytest.param(3, id='the last one')]
)
def test_posterior_pairs_plots_an_absent_parameter_as_if_it_were_left_out(
    assert_same_plot: Callable[[Axes, Axes], None], absent: int
) -> None:
    """A padded dataset marks a parameter it lacks by NaN draws, and its prior and name may hold
    anything.
    """
    draws, prior, ground_truth = _build_densities()
    expected = _plot_pairs(draws, prior, ground_truth, names=NAMES)
    padded_draws = np.insert(draws, absent, np.nan, axis=1)  # (s, p + 1)
    padded_prior = np.insert(prior, absent, 1.0, axis=1)  # (s, p + 1)
    padded_truth = np.insert(ground_truth, absent, np.nan)  # (p + 1,)
    names = NAMES[:absent] + ['absent'] + NAMES[absent:]
    axes = _plot_pairs(padded_draws, padded_prior, padded_truth, names=names)
    assert axes.shape == expected.shape
    for ax, expected_ax in zip(axes[0, 0].figure.axes, expected[0, 0].figure.axes, strict=True):
        assert_same_plot(ax, expected_ax)


def test_legend_names_the_posterior_and_the_prior_of_a_pair_grid_once() -> None:
    axes = _plot_pairs(*_build_densities())
    figure = axes[0, 0].figure
    plotting.legend(figure)
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ['Prior', 'Posterior']
