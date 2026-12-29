"""plotting/agreement.py defines the plots for the agreement panel: each parameter's bias and
sigma ratio, the empirical cumulative distribution function (ECDF) of its distance metrics, and
its marginals for a single dataset. Each plot scores the draws first, and its `_from_scores`
variant visualizes the scores it is given. Exception: The marginals have none, since they visualize
the draws themselves.

Agreement's distance metrics are the Wasserstein-1 distance (W1) and the probability integral
transform (PIT) distance.

contents:
---------
location_scale_from_scores   plots each parameter's sigma ratio against its bias
location_scale               scores and plots each parameter's sigma ratio against its bias
distance_from_scores         plots the ECDF of each parameter's distances, beside their null
w1_distance                  scores and plots the ECDF of each parameter's W1, beside its null
marginal                     for a single dataset, scores and plots each parameter's ECDFs
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes

from bayesvet import agreement, nulls, summaries
from bayesvet.plotting import look
from bayesvet.utils import find_absent_in_draws, normalize_weights

# =====================================================================================
# bias and sigma ratio
# =====================================================================================


def location_scale_from_scores(
    ax: Axes,
    bias: np.ndarray,  # (b, p)
    sigma_ratio: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Plots each parameter's sigma ratio against its bias."""
    look.plot_scatter(ax, bias, sigma_ratio, names, colors)
    # a candidate in agreement sits where both lines cross
    ax.axvline(0, **look.GUIDE)
    ax.axhline(1, **look.GUIDE)
    # a sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it
    ax.set_yscale('log')
    look.set_decimal_ticks(ax.yaxis)
    look.style_axes(ax, 'Bias', 'Sigma Ratio')
    look.annotate(ax, annotations, corner)


def location_scale(
    ax: Axes,
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
    names: list[str] | None = None,
    colors: list[str] | None = None,
    show_scores: bool = True,
) -> None:
    """Plots each parameter's sigma ratio against its bias, with both medians over the datasets
    averaged over the present parameters.
    """
    bias = agreement.bias(candidate, reference, weights)  # (b, p)
    sigma_ratio = agreement.sigma_ratio(candidate, reference, weights)  # (b, p)
    annotations = {
        'bias': _average_medians(bias),
        'sigma ratio': _average_medians(sigma_ratio),
    }
    if not show_scores:
        annotations = None
    location_scale_from_scores(ax, bias, sigma_ratio, names, colors, annotations)


# =====================================================================================
# distances
# =====================================================================================


def distance_from_scores(
    ax: Axes,
    distances: np.ndarray,  # (b, p)
    null: np.ndarray | None = None,  # (b, p)
    names: list[str] | None = None,
    colors: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    metric: str = 'Distance',
    corner: look.Corner = 'upper left',
) -> None:
    """Plots the ECDF over the datasets of each parameter's distance (e.g. W1 or the PIT
    distance). If a `null` is provided, its ECDF pooled over the parameters is plotted as a dashed
    black line.
    """
    look.plot_steps(ax, distances, names, colors)
    if null is not None:
        # pool the nulls into one line, since a distance reads on one scale for every parameter
        pooled = null[~np.isnan(null)]
        # dash the null, so that the lines of a candidate in agreement show below it
        # black sets it apart from the gray guides, which are fixed lines
        ax.ecdf(pooled, color='black', linestyle='--', linewidth=2, alpha=0.7, label='Null')
    # a candidate in agreement and one far off differ by orders of magnitude
    ax.set_xscale('log')
    # only tick twice per decade, so that the labels stay apart in a small cell
    look.set_decimal_ticks(ax.xaxis, subs=(1, 3))
    look.style_axes(ax, metric, 'ECDF')
    look.annotate(ax, annotations, corner)


def w1_distance(
    ax: Axes,
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
    names: list[str] | None = None,
    colors: list[str] | None = None,
    show_scores: bool = True,
) -> None:
    """Plots the ECDF of each parameter's W1 over the datasets beside its null, with the median W1
    over the datasets averaged over the present parameters.

    An unweighted candidate is plotted beside its permutation null, with the p-value averaged over
    every dataset's present parameters. A weighted candidate's draws are not exchangeable with the
    reference's, so it is plotted beside the random-split null of the reference, which has no
    p-value.
    """
    if weights is None:
        comparison = nulls.permutation_null(agreement.w1_distance, candidate, reference, rng)
        w1 = comparison.statistic  # (b, p)
        # plot one permutation's scores, one per dataset and parameter like the distances
        null = comparison.null[0]  # (b, p)
        annotations = {
            'W1 dist.': _average_medians(w1),
            'p-value': float(np.nanmean(comparison.p_value)),
        }
    else:
        w1 = agreement.w1_distance(candidate, reference, weights)  # (b, p)
        null = nulls.random_split_null(agreement.w1_distance, reference, rng)  # (b, p)
        annotations = {'W1 dist.': _average_medians(w1)}
    metric = 'Distance'  # the box names W1
    if not show_scores:
        annotations = None
        metric = 'W1 Distance'
    distance_from_scores(ax, w1, null, names, colors, annotations, metric, corner='lower right')


# =====================================================================================
# marginals
# =====================================================================================


def marginal(
    axes: Sequence[Axes],
    candidate: np.ndarray,  # (s, p)
    reference: np.ndarray,  # (s', p)
    weights: np.ndarray | None = None,  # (s,), of the candidate's draws
    show_scores: bool = True,
    color: str = look.POSTERIOR_COLOR,
) -> None:
    """Plots the ECDFs of each parameter's draws for a single dataset, one parameter per Axes. Both
    samples are standardized by the reference's mean and SD, so that the shaded area between their
    ECDFs is the candidate's W1. If `weights` are provided, the candidate's ECDF is weighted. The
    candidate is plotted in the specified `color`. The score box shows the W1 and the PIT distance.
    An absent parameter's Axes stays empty.
    """
    # the scores take a batch of one dataset
    batched_weights = None if weights is None else weights[None]  # (1, s)
    w1 = agreement.w1_distance(candidate[None], reference[None], batched_weights)  # (1, p)
    pit_distance = agreement.pit_distance(
        candidate[None], reference[None], batched_weights
    )  # (1, p)
    absent = find_absent_in_draws(reference[None])[0]  # (p,)
    for j in np.flatnonzero(~absent):
        _plot_marginal(axes[j], candidate[:, j], reference[:, j], weights, color)
        annotations = {'W1 dist.': float(w1[0, j]), 'PIT dist.': float(pit_distance[0, j])}
        if not show_scores:
            annotations = None
        look.annotate(axes[j], annotations, 'lower right')


def _plot_marginal(
    ax: Axes,
    candidate: np.ndarray,  # (s,)
    reference: np.ndarray,  # (s',)
    weights: np.ndarray | None,  # (s,)
    color: str,
) -> None:
    """Plots both ECDFs and the area between them, without the box of scores."""
    # read the draws in reference SDs from the reference's mean, so that the area between both
    # ECDFs is W1 and the candidate's mean is its bias
    means, sds = summaries.measure_moments(reference[:, None])  # (1,), (1,)
    standardized_candidate = (candidate - means) / sds  # (s,)
    standardized_reference = (reference - means) / sds  # (s',)
    # both ECDFs stay flat between the pooled draws, so the area between them is a sum of
    # rectangles on this grid
    grid = np.sort(np.concatenate([standardized_candidate, standardized_reference]))  # (s + s',)
    candidate_steps = normalize_weights(weights, candidate.shape)  # (s,)
    reference_steps = normalize_weights(None, reference.shape)  # (s',)
    candidate_ecdf = _compute_ecdf(standardized_candidate, candidate_steps, grid)  # (s + s',)
    reference_ecdf = _compute_ecdf(standardized_reference, reference_steps, grid)  # (s + s',)
    look.shade_gap(ax, grid, candidate_ecdf, reference_ecdf, color, step='post')
    ax.ecdf(
        standardized_candidate,
        weights=candidate_steps,
        color=color,
        label='Candidate',
        **look.LINE,
    )
    # dash the reference, so that the line of a candidate in agreement shows below it
    ax.ecdf(
        standardized_reference,
        color=look.REFERENCE_COLOR,
        linestyle='--',
        label='Reference',
        **look.LINE,
    )
    look.set_round_ticks(ax.yaxis)
    look.style_axes(ax, 'Standardized draw', 'ECDF over draws')


def _compute_ecdf(
    draws: np.ndarray,  # (s,)
    steps: np.ndarray,  # (s,)
    grid: np.ndarray,  # (g,)
) -> np.ndarray:
    """Returns the ECDF of the draws at each point of the grid, each draw stepping up by its
    step.
    """
    order = np.argsort(draws)  # (s,)
    heights = np.concatenate([[0.0], np.cumsum(steps[order])])  # (s + 1,)
    positions = np.searchsorted(draws[order], grid, side='right')  # (g,)
    return heights[positions]  # (g,)


# =====================================================================================
# shared steps
# =====================================================================================


def _average_medians(
    scores: np.ndarray,  # (b, p)
) -> float:
    """Returns the median of each parameter's scores over the datasets it occurs in, averaged over
    the present parameters.
    """
    # numpy warns on the median of a parameter that occurs in no dataset
    present = ~np.all(np.isnan(scores), axis=0)  # (p,)
    medians = np.nanmedian(scores[:, present], axis=0)  # one per present parameter
    return float(np.mean(medians))
