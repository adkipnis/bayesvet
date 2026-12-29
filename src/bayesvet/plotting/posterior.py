"""plotting/posterior.py defines the plots of a single dataset's posterior: the density of each
parameter over that of its prior, and the pairs of its parameters. Both visualize the draws
themselves, so they have no `_from_scores` variant.

contents:
---------
posterior_density   plots each parameter's posterior over its prior
posterior_pairs     plots each pair of parameters of the posterior
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from bayesvet import summaries
from bayesvet.plotting import look
from bayesvet.utils import (
    compute_kde,
    compute_pair_kde,
    find_absent_in_draws,
    measure_bandwidth,
)

# =====================================================================================
# posterior density
# =====================================================================================

# the ground truth, darker than the prior and plotted below the densities
_TRUTH_COLOR = 'dimgray'
_TRUTH_LINE = {'linestyle': '--', 'color': _TRUTH_COLOR, 'linewidth': 2, 'zorder': 1}

# extend the x-range by _REACH bandwidths beyond the posterior's draws on both sides, where its
# density is close to 0
_REACH = 3

# cap the x-range at _CAP_SDS × the posterior SD on both sides
# to keep the posterior visible under wide priors
_CAP_SDS = 12

# set the y-axis high enough that the mode of the posterior density reaches at most 80%
_PEAK_SHARE = 0.8


def posterior_density(
    axes: Sequence[Axes],
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None = None,  # (s, p)
    ground_truth: np.ndarray | None = None,  # (p,)
    weights: np.ndarray | None = None,  # (s,)
    show_scores: bool = True,
) -> None:
    """Plots each parameter's posterior density for a single dataset, one parameter per Axes.
    If `prior` draws are provided, the prior's density is plotted behind it, and the score box
    shows the posterior contraction. If a `ground_truth` is provided, a vertical dashed line
    marks it. An absent parameter's Axes stays empty.

    Both lines run from the lowest to the highest draw of the posterior and the prior together.
    Without a `prior`, the posterior's line stops at its own outermost draws.

    The x-range spans the posterior, the ground truth and the prior's draws within 12 posterior SDs
    of the posterior mean. The y-range starts at 0 and leaves room for the box above the highest
    density.
    """
    absent = find_absent_in_draws(draws[None])[0]  # (p,)
    for j in np.flatnonzero(~absent):
        _plot_density(axes[j], j, draws, prior, ground_truth, weights, show_scores)


def _plot_density(
    ax: Axes,
    j: int,
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None,  # (s, p)
    ground_truth: np.ndarray | None,  # (p,)
    weights: np.ndarray | None,  # (s,)
    show_scores: bool,
) -> None:
    """Plots parameter j's posterior density over its prior's on the Axes."""
    means, sds = summaries.measure_moments(draws[:, [j]], weights)  # (1,), (1,)
    mean = float(means[0])
    sd = float(sds[0])
    lowest, highest = _find_support(j, draws, prior)
    grid = _space_grid(lowest, highest, mean, sd)  # (g,)
    annotations = None
    if prior is not None:
        start = max(float(prior[:, j].min()), mean - _CAP_SDS * sd)
        end = min(float(prior[:, j].max()), mean + _CAP_SDS * sd)
        style = {'color': look.PRIOR_COLOR, 'label': 'Prior'}
        _plot_line(ax, grid, prior[:, j], None, start, end, style)
        _, prior_sds = summaries.measure_moments(prior[:, [j]])  # (1,)
        contraction = summaries.measure_contraction(draws[:, [j]], prior_sds**2, weights)  # (1,)
        annotations = {'contr.': float(contraction[0])}
    if not show_scores:
        annotations = None
    start, end = _find_range(j, draws, prior, weights)
    style = {'color': look.POSTERIOR_COLOR, 'label': 'Posterior'}
    _plot_line(ax, grid, draws[:, j], weights, start, end, style)
    if ground_truth is not None:
        ax.axvline(ground_truth[j], **_TRUTH_LINE)
    # add room above the peak to the data limits
    peak = ax.dataLim.y1
    ax.update_datalim([(start, peak / _PEAK_SHARE)])
    look.style_axes(ax, 'Draw', 'Density')
    look.annotate(ax, annotations, 'upper left')


def _find_support(
    j: int,
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None,  # (s, p)
) -> tuple[float, float]:
    """Returns parameter j's lowest and highest draw of the posterior and the prior together, which
    show how far its support reaches (e.g. to a correlation of 1).
    """
    values = draws[:, j]
    if prior is not None:
        values = np.concatenate([values, prior[:, j]])
    return float(values.min()), float(values.max())


def _space_grid(lowest: float, highest: float, mean: float, sd: float) -> np.ndarray:
    """Returns the x-values of both lines from the lowest to the highest draw, given the mean and
    the SD of the posterior.

    A wide prior can span thousands of posterior SDs, so an evenly spaced grid may have hardly any
    point near the posterior. Instead, we space the points evenly in the asinh of the posterior's
    z-scores, which is linear around 0 and logarithmic further out (on both sides). The points are
    thus dense around the posterior and sparse in the prior's tails.
    """
    ends = np.arcsinh((np.array([lowest, highest]) - mean) / sd)
    return mean + sd * np.sinh(np.linspace(ends[0], ends[1], look.GRID_POINTS))  # (g,)


def _plot_line(
    ax: Axes,
    grid: np.ndarray,  # (g,)
    values: np.ndarray,  # (s,)
    weights: np.ndarray | None,  # (s,)
    start: float,
    end: float,
    style: dict[str, str],
) -> None:
    """Plots the density of the values over the whole grid, but extends the data limits only to its
    part from `start` to `end`. This way, the line still spans the whole cell if a wider posterior
    in the same column stretches the shared x-axis.
    """
    densities = compute_kde(values, grid, weights)  # (g,)
    # add the line as a bare artist, since `ax.plot` would extend the data limits to the whole grid
    ax.add_artist(Line2D(grid, densities, **style, **look.LINE))
    shown = (grid >= start) & (grid <= end)  # (g,)
    # a posterior beyond every prior draw leaves none of the prior within the cap
    if shown.any():
        ax.update_datalim([(start, 0.0), (end, float(densities[shown].max()))])


def _find_range(
    j: int,
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None,  # (s, p)
    weights: np.ndarray | None,  # (s,)
) -> tuple[float, float]:
    """Returns the x-values between which parameter j's posterior is shown. It gets _REACH
    bandwidths beside its outermost draws to thin out, but only within the support.
    """
    lowest, highest = _find_support(j, draws, prior)
    reach = _REACH * measure_bandwidth(draws[:, j], weights)
    start = max(float(draws[:, j].min()) - reach, lowest)
    end = min(float(draws[:, j].max()) + reach, highest)
    return start, end


# =====================================================================================
# posterior pairs
# =====================================================================================

# leave this share of a parameter's range free on both sides (matplotlib's default margin)
_MARGIN = 0.05

# the share of the posterior in each region and the opacity of the region
_REGIONS = {0.95: look.OUTER_ALPHA, 0.5: look.INNER_ALPHA}

# the number of points on each axis of the grid of a pair's density
_PAIR_POINTS = 64

# the points of the draws (the mean area, if weighted)
_POINT_AREA = 20
_POINTS = {'alpha': 0.25, 'linewidths': 0, 'zorder': 2}

# the ground truth of a pair, above its regions and points
_TRUTH_MARKER = {
    'marker': 'X',
    's': 150,
    'color': _TRUTH_COLOR,
    'edgecolors': 'white',
    'linewidths': 1.5,
    'zorder': 3,
}


def posterior_pairs(
    axes: np.ndarray,  # (present, present)
    draws: np.ndarray,  # (s, p)
    prior: np.ndarray | None = None,  # (s, p)
    ground_truth: np.ndarray | None = None,  # (p,)
    weights: np.ndarray | None = None,  # (s,)
    names: list[str] | None = None,
    show_scores: bool = True,
) -> None:
    """Plots each pair of parameters of the posterior for a single dataset, on the axes of
    `pair_grid`. An absent parameter gets no row and no column.

    - **Diagonal:** the `posterior_density` of each parameter, scaled to the height of the cell.
    - **Below the diagonal:** the regions that hold 50% and 95% of the density of each pair.
    - **Above the diagonal:** the draws of each pair (with areas proportional to the `weights`).

    If a `ground_truth` is provided, a vertical dashed line marks it on the diagonal, and an X marks
    it in the other cells. If `names` are provided (one per parameter, also for the absent ones),
    they replace the indices as labels.

    Each parameter spans its posterior, widened to the ground truth. Thus, a wide prior doesn't
    shrink the regions and points.
    """
    if names is None:
        names = [str(j) for j in range(draws.shape[1])]
    absent = find_absent_in_draws(draws[None])[0]  # (p,)
    present = np.flatnonzero(~absent)
    grids = {}
    # fill the diagonal first, since it sets the limits of its row and its column
    for ax, j in zip(np.diag(axes), present):
        low, high = _find_range(j, draws, prior, weights)
        grids[j] = np.linspace(low, high, _PAIR_POINTS)  # (g,)
        if ground_truth is not None:
            low = min(low, float(ground_truth[j]))
            high = max(high, float(ground_truth[j]))
        margin = _MARGIN * (high - low)
        ax.set_xlim(low - margin, high + margin)
        ax.set_ylim(low - margin, high + margin)
        # plot the densities on a twin Axes with a y-axis of its own, since the y-axis of the cell
        # belongs to the parameter of its row
        twin = ax.twinx(box_aspect=ax.get_box_aspect())
        _plot_density(twin, j, draws, prior, ground_truth, weights, show_scores)
        twin.set_axis_off()
    for row, i in zip(axes, present):
        for ax, j in zip(row, present):
            if i > j:
                _plot_regions(ax, grids[j], grids[i], draws[:, [j, i]], weights)
            elif i < j:
                _plot_points(ax, draws[:, [j, i]], weights)
            if ground_truth is not None and i != j:
                ax.scatter(ground_truth[j], ground_truth[i], **_TRUTH_MARKER)
            # give the y-axis the ticks that `style_axes` gives the x-axis, so that a parameter has
            # the same ticks on its row and its column
            look.set_round_ticks(ax.yaxis)
            look.style_axes(ax, names[j], names[i])


def _plot_regions(
    ax: Axes,
    x: np.ndarray,  # (g,)
    y: np.ndarray,  # (g,)
    pair: np.ndarray,  # (s, 2)
    weights: np.ndarray | None,  # (s,)
) -> None:
    """Fills the smallest regions of the grid that hold 50% and 95% of the pair's density."""
    densities = compute_pair_kde(pair, x, y, weights)  # (g, g)
    # add up the densities from the highest one down, until they hold the share of each region
    descending = np.sort(densities, axis=None)[::-1]  # (g²,)
    held = np.cumsum(descending) / descending.sum()  # (g²,)
    outer, inner = descending[np.searchsorted(held, list(_REGIONS))]
    # under heavy tails, a single point may hold both shares, but `contourf` needs rising levels
    inner = max(inner, np.nextafter(outer, np.inf))
    colors = [to_rgba(look.POSTERIOR_COLOR, alpha) for alpha in _REGIONS.values()]
    ax.contourf(x, y, densities, levels=[outer, inner], colors=colors, extend='max')


def _plot_points(
    ax: Axes,
    pair: np.ndarray,  # (s, 2)
    weights: np.ndarray | None,  # (s,)
) -> None:
    """Plots the draws of a pair as points."""
    areas = _POINT_AREA
    if weights is not None:
        areas = _POINT_AREA * weights / weights.mean()  # (s,)
    # keep the points as vectors (rasterized, a PDF of 6 parameters takes gigabytes of memory)
    ax.scatter(pair[:, 0], pair[:, 1], s=areas, color=look.POSTERIOR_COLOR, **_POINTS)
