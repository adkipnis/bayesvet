"""agreement.py defines the plots of agreement's outputs: each parameter's bias and sigma ratio,
the empirical cumulative distribution function (ECDF) of its distances, and its marginals in one
dataset. Each plot draws the scores it is given, and its wrapper scores the draws first.

contents:
---------
location_scale        draws each parameter's sigma ratio against its bias
plot_location_scale   scores and draws each parameter's sigma ratio against its bias
distance              draws the ECDF of each parameter's distances, beside their null
plot_w1_distance      scores and draws the ECDF of each parameter's W1, beside its null
marginal              draws the ECDFs of one parameter's draws in one dataset, shading the area
plot_marginal         scores and draws one parameter's marginals in one dataset
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from bayesvet import agreement, nulls, summaries
from bayesvet.plotting import look
from bayesvet.utils import normalize_weights

# =====================================================================================
# bias and sigma ratio
# =====================================================================================


def location_scale(
    ax: Axes,
    bias: np.ndarray,  # (b, p)
    sigma_ratio: np.ndarray,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws each parameter's sigma ratio against its bias."""
    look.draw_scatter(ax, bias, sigma_ratio, names)
    # a candidate in agreement sits where both lines cross
    ax.axvline(0, **look.GUIDE)
    ax.axhline(1, **look.GUIDE)
    # a sigma ratio of 1/2 lies as far below 1 as one of 2 lies above it
    ax.set_yscale('log')
    look.set_decimal_ticks(ax.yaxis)
    look.style_axes(ax, 'Bias', 'Sigma Ratio')
    look.annotate(ax, annotations, corner)


def plot_location_scale(
    ax: Axes,
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
    names: list[str] | None = None,
) -> None:
    """Draws each parameter's sigma ratio against its bias, with both medians over the datasets
    averaged over the parameters.
    """
    bias = agreement.bias(candidate, reference, weights)  # (b, p)
    sigma_ratio = agreement.sigma_ratio(candidate, reference, weights)  # (b, p)
    annotations = {
        'bias': _average_medians(bias),
        'sigma ratio': _average_medians(sigma_ratio),
    }
    location_scale(ax, bias, sigma_ratio, names, annotations)


# =====================================================================================
# distances
# =====================================================================================


def distance(
    ax: Axes,
    distances: np.ndarray,  # (b, p)
    null: np.ndarray | None = None,  # (b, p)
    names: list[str] | None = None,
    annotations: dict[str, float] | None = None,
    metric: str = 'Distance',
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDF over the datasets of each parameter's distance (e.g. the Wasserstein-1
    distance or the probability integral transform distance), and in grey the ECDF of the null if
    given.
    """
    look.draw_steps(ax, distances, names)
    if null is not None:
        # a distance reads on one scale for every parameter, so one line pools their nulls,
        # drawn dashed above the lines of a candidate in agreement, which would hide it
        pooled = null[~np.isnan(null)]
        ax.ecdf(pooled, color='grey', linestyle='--', linewidth=2, alpha=0.7, label='Null')
    # a candidate in agreement and one far off differ by orders of magnitude
    ax.set_xscale('log')
    look.set_decimal_ticks(ax.xaxis)
    look.style_axes(ax, metric, 'ECDF')
    look.annotate(ax, annotations, corner)


def plot_w1_distance(
    ax: Axes,
    candidate: np.ndarray,  # (b, s, p)
    reference: np.ndarray,  # (b, s', p)
    rng: np.random.Generator,
    weights: np.ndarray | None = None,  # (b, s), of the candidate's draws
    names: list[str] | None = None,
) -> None:
    """Draws the ECDF of each parameter's Wasserstein-1 distance (W1) over the datasets beside its
    null, with the median W1 over the datasets averaged over the parameters.
    An unweighted candidate is drawn beside its permutation null, with the mean p-value.
    A weighted candidate's draws are not exchangeable with the reference's, so it is drawn beside
    the random-split null of the reference, which has no p-value.
    """
    if weights is None:
        comparison = nulls.permutation_null(agreement.w1_distance, candidate, reference, rng)
        w1 = comparison.statistic  # (b, p)
        # one permutation's scores, like the distances one per dataset and parameter
        null = comparison.null[0]  # (b, p)
        # an absent parameter's p-value is NaN, and the mean leaves it out
        annotations = {
            'W1': _average_medians(w1),
            'p-value': float(np.nanmean(comparison.p_value)),
        }
    else:
        w1 = agreement.w1_distance(candidate, reference, weights)  # (b, p)
        null = nulls.random_split_null(agreement.w1_distance, reference, rng)  # (b, p)
        annotations = {'W1': _average_medians(w1)}
    distance(ax, w1, null, names, annotations, metric='W1 Distance', corner='lower right')


# =====================================================================================
# marginals
# =====================================================================================


def marginal(
    ax: Axes,
    candidate: np.ndarray,  # (s,)
    reference: np.ndarray,  # (s',)
    weights: np.ndarray | None = None,  # (s,)
    annotations: dict[str, float] | None = None,
    corner: look.Corner = 'upper left',
) -> None:
    """Draws the ECDFs of one parameter's draws in one dataset, the candidate's weighted if given,
    and shades the area between them, which is the candidate's Wasserstein-1 distance (W1).
    """
    # the draws read in reference SDs from the reference's mean, as bias and W1 read them
    means, sds = summaries.measure_moments(reference[:, None])  # (1,), (1,)
    candidate_scaled = (candidate - means) / sds  # (s,)
    reference_scaled = (reference - means) / sds  # (s',)
    # both ECDFs stay flat between the pooled draws, so the area between them is a sum of
    # rectangles on this grid
    grid = np.sort(np.concatenate([candidate_scaled, reference_scaled]))  # (s + s',)
    candidate_steps = normalize_weights(weights, candidate.shape)  # (s,)
    reference_steps = normalize_weights(None, reference.shape)  # (s',)
    candidate_ecdf = _compute_ecdf(candidate_scaled, candidate_steps, grid)  # (s + s',)
    reference_ecdf = _compute_ecdf(reference_scaled, reference_steps, grid)  # (s + s',)
    ax.fill_between(
        grid, candidate_ecdf, reference_ecdf, step='post', color='crimson', alpha=0.25, linewidth=0
    )
    # metabeta's colors of the marginals, the reference drawn dashed above the line of a candidate
    # in agreement, which would hide it
    ax.ecdf(
        candidate_scaled, weights=candidate_steps, color='darkgreen', label='Candidate', **look.LINE
    )
    ax.ecdf(reference_scaled, color='darkgoldenrod', linestyle='--', label='Reference', **look.LINE)
    look.style_axes(ax, 'Standardized Draw', 'ECDF over Draws')
    look.annotate(ax, annotations, corner)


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


def plot_marginal(
    ax: Axes,
    candidate: np.ndarray,  # (s,)
    reference: np.ndarray,  # (s',)
    weights: np.ndarray | None = None,  # (s,)
) -> None:
    """Draws the ECDFs of one parameter's draws in one dataset, with the candidate's W1 and PIT
    distance.
    """
    # the scores take a batch of one dataset and one parameter
    batched_candidate = candidate[None, :, None]  # (1, s, 1)
    batched_reference = reference[None, :, None]  # (1, s', 1)
    batched_weights = None if weights is None else weights[None]  # (1, s)
    w1 = agreement.w1_distance(batched_candidate, batched_reference, batched_weights)  # (1, 1)
    pit_distance = agreement.pit_distance(
        batched_candidate, batched_reference, batched_weights
    )  # (1, 1)
    annotations = {'W1': float(w1[0, 0]), 'PIT Δ': float(pit_distance[0, 0])}
    marginal(ax, candidate, reference, weights, annotations, corner='lower right')


# =====================================================================================
# shared steps
# =====================================================================================


def _average_medians(
    scores: np.ndarray,  # (b, p)
) -> float:
    """The median of each parameter's scores over the datasets that hold it, averaged over the
    parameters that any dataset holds.
    """
    # numpy warns on the median of a parameter that no dataset holds
    held = ~np.all(np.isnan(scores), axis=0)  # (p,)
    medians = np.nanmedian(scores[:, held], axis=0)  # one per held parameter
    return float(np.mean(medians))
