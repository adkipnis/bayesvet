"""likelihood.py defines functions to score a posterior predictive by the density it assigns to
observed outcomes.

The log predictive of an observed outcome is the log of its likelihood averaged over the
posterior draws. On the outcomes used for fitting the method, the log predictive is optimistic.
Leave-one-out cross-validation (LOO) scores each outcome under a posterior that was fit without
it. Pareto-smoothed importance sampling (PSIS) approximates this posterior by reweighting the
draws, as refitting the method once per outcome is too inefficient (Vehtari et al., 2017).

contents:
---------
nll           averages the negative log predictive over a dataset's outcomes
lpd           sums the log predictive over a dataset's outcomes
Loo           holds the log predictive of PSIS-LOO and its diagnostic k̂
loo           estimates each outcome's log predictive as if it were left out of the fit
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bayesvet.utils import (
    average_present,
    log_normalize_weights,
    normalize_weights,
    split_chunks,
    sum_present,
)

# =====================================================================================
# the log predictive
# =====================================================================================


def nll(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """Returns the negative log predictive density (NLL), averaged over a dataset's outcomes. It
    gets smaller as the observed outcomes are likelier under the posterior (inf if an outcome is
    impossible under it). It is optimistic on the outcomes used for fitting, which `loo` corrects.

    NLL = -1/n Σ_i log(Σ_s w_s p(y_i | θ_s)), with p(y_i | θ_s) the likelihood of outcome y_i under
    draw θ_s and w_s the normalized weight of that draw (1/s without weights).

    `pointwise=True` returns the NLL per outcome instead.
    """
    log_densities = _measure_log_densities(log_likelihood, weights)  # (b, n)
    if pointwise:
        return -log_densities  # (b, n)
    return -average_present(log_densities)  # (b,)


def lpd(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """Returns the log pointwise predictive density (LPD), summed over a dataset's outcomes, as
    the literature on LOO reports it. It gets larger as the observed outcomes are likelier under
    the posterior (-inf if an outcome is impossible under it). It is optimistic on the outcomes
    used for fitting, so `loo` estimates the expected log predictive density (ELPD) of new
    outcomes instead (Vehtari et al., 2017).

    LPD = Σ_i log(Σ_s w_s p(y_i | θ_s)), with p(y_i | θ_s) the likelihood of outcome y_i under
    draw θ_s and w_s the normalized weight of that draw (1/s without weights).

    `pointwise=True` returns the LPD per outcome instead.
    """
    log_densities = _measure_log_densities(log_likelihood, weights)  # (b, n)
    if pointwise:
        return log_densities  # (b, n)
    return sum_present(log_densities)  # (b,)


# =====================================================================================
# leave-one-out
# =====================================================================================


@dataclass(frozen=True)
class Loo:
    """The NLL and ELPD of PSIS-LOO and each outcome's k̂."""

    nll: np.ndarray  # (b,), or (b, n) per outcome
    elpd: np.ndarray  # (b,), or (b, n) per outcome
    khat: np.ndarray  # (b, n), the shape of each outcome's Pareto tail


def loo(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> Loo:
    """Returns the log predictive of each outcome as if that outcome were left out of the fit.
    Leaving an outcome out reweights each draw by the inverse of its likelihood. PSIS smooths
    these importance ratios by replacing the largest ones by the quantiles of a fitted Pareto
    tail. The shape k̂ of that tail is high where a few draws dominate. Vehtari et al. (2024)
    recommend a k̂ below min(1 - 1/log10 s, 0.7). A tail that PSIS cannot fit gets k̂ = inf.

    ELPD = Σ_i log(Σ_s r̃_is p(y_i | θ_s)/Σ_s r̃_is) and NLL = -ELPD/n, with r̃_is the smoothed
    ratios r_is = w_s/p(y_i | θ_s) and w_s the normalized weight of draw θ_s (1/s without weights).

    The supplied `weights` are multiplied by the new ones. Supplied weights that PSIS already
    smoothed are thus smoothed a second time, which lowers k̂ slightly.

    `pointwise=True` returns the NLL and ELPD per outcome instead.

    Follows the steps of arviz-stats 1.3.3, but runs on chunks of outcomes to bound its memory.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    b, s, n = log_likelihood.shape
    if s < 30:
        raise ValueError(f'LOO needs at least 30 draws, not {s}')
    present = _find_present(log_likelihood)  # (b, n)
    datasets, outcomes = np.nonzero(present)  # (present outcomes,)
    log_weights = log_normalize_weights(weights, shape=(b, s))
    corrections = log_weights - log_weights.max(axis=1, keepdims=True)  # (b, s)
    log_densities = np.full((b, n), np.nan)
    khat = np.full((b, n), np.nan)
    for chunk in split_chunks(len(datasets), s):
        row_datasets = datasets[chunk]  # (chunk,)
        row_outcomes = outcomes[chunk]  # (chunk,)
        rows = log_likelihood[row_datasets, :, row_outcomes]  # (chunk, s)
        row_corrections = corrections[row_datasets]  # (chunk, s)
        scores, khats = _run_psis_loo(rows, row_corrections)  # (chunk,), (chunk,)
        log_densities[row_datasets, row_outcomes] = scores
        khat[row_datasets, row_outcomes] = khats
    if pointwise:
        return Loo(nll=-log_densities, elpd=log_densities, khat=khat)
    return Loo(nll=-average_present(log_densities), elpd=sum_present(log_densities), khat=khat)


# -------------------------------------------------------------------------------------
# log ratios -> Pareto tail -> log predictive
# -------------------------------------------------------------------------------------


def _run_psis_loo(rows: np.ndarray, corrections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Runs PSIS-LOO on each row of a chunk based on its log-likelihood. The optional importance
    weights enter as corrections, i.e. their logs minus the largest one (0 where no weights were
    provided). Returns the log predictive and k̂ per row.
    """
    positive = corrections > -np.inf  # (chunk, s)
    # leaving out outcome i reweights draw s by w_s / p(y_i | θ_s), which a density of 0 makes inf
    if np.any((rows == -np.inf) & positive):
        raise ValueError(
            'LOO needs a finite log-likelihood in every draw of positive weight, not -inf'
        )
    # a draw of weight 0 keeps a ratio of 0, even where its log-likelihood is -inf
    rows = np.where(positive, rows, 0.0)  # (chunk, s)
    log_ratios = corrections - rows  # (chunk, s)
    log_ratios -= log_ratios.max(axis=1, keepdims=True)
    log_ratios, khats = _smooth_tails(log_ratios)  # (chunk, s), (chunk,)
    log_sums = np.log(np.sum(np.exp(log_ratios), axis=1))  # (chunk,)
    log_densities = _log_sum_exp((log_ratios + rows).T) - log_sums  # (chunk,)
    return log_densities, khats  # (chunk,), (chunk,)


def _smooth_tails(log_ratios: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replaces the largest log ratios of each row by the quantiles of a Pareto tail fitted to
    them. Returns the smoothed log ratios and k̂ (inf where the tail cannot be fitted).

    Follows the steps of `_get_ps_tails`, `_ps_tail` and `_gpinv` in arviz-stats 1.3.3, but on
    all rows of a chunk at once.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    s = log_ratios.shape[1]
    if s > 225:  # the tail's length at r_eff = 1 (Vehtari et al., 2024)
        tail_draws = math.floor(3 * math.sqrt(s))
    else:
        tail_draws = math.floor(s / 5)
    # the tail and the largest ratio below it
    cut = s - tail_draws - 1
    top_order = np.argpartition(log_ratios, cut, axis=1)[:, cut:]  # (chunk, tail + 1)
    top = np.take_along_axis(log_ratios, top_order, axis=1)  # (chunk, tail + 1)
    ranks = np.argsort(top, axis=1)  # (chunk, tail + 1)
    top = np.take_along_axis(top, ranks, axis=1)  # (chunk, tail + 1)
    tail_order = np.take_along_axis(top_order, ranks, axis=1)[:, 1:]  # (chunk, tail)
    cutoffs = top[:, :1]  # (chunk, 1)
    tail = top[:, 1:]  # (chunk, tail)
    maxima = tail[:, -1:]  # (chunk, 1)
    exceedances = np.exp(tail) - np.exp(cutoffs)  # (chunk, tail)
    khats, sigmas = _fit_pareto(exceedances)  # (chunk,)
    probabilities = np.arange(0.5, tail_draws) / tail_draws  # (tail,)
    # a row without a finite k̂ keeps its tail (placeholders of 1 spare it the arithmetic)
    fitted = np.isfinite(khats)[:, None]  # (chunk, 1)
    shapes = np.where(fitted, khats[:, None], 1.0)  # (chunk, 1)
    scales = np.where(fitted, sigmas[:, None], 1.0)  # (chunk, 1)
    # the Pareto tail's quantiles at the tail's midpoints, capped at its largest ratio
    quantiles = (
        np.exp(cutoffs) + scales * np.expm1(-shapes * np.log1p(-probabilities)) / shapes
    )  # (chunk, tail)
    smoothed = np.minimum(np.log(quantiles), maxima)  # (chunk, tail)
    np.put_along_axis(log_ratios, tail_order, np.where(fitted, smoothed, tail), axis=1)
    return log_ratios, khats  # (chunk, s), (chunk,)


def _fit_pareto(exceedances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the shape k̂ and scale σ of a generalized Pareto distribution fitted to each row's
    sorted exceedances (k̂ = inf where the first quartile of a row does not exceed its minimum or
    underflows, or where the fit fails). Uses the empirical Bayes estimate of Zhang & Stephens
    (2009) with the prior on k̂ of Vehtari et al. (2024).

    Follows the steps of `_gpdfit` in arviz-stats 1.3.3, but on all rows of a chunk at once.

    See https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py.
    """
    tail_draws = exceedances.shape[1]
    grid_points = 30 + int(tail_draws**0.5)
    quartile = int((tail_draws / 4 + 0.5) - 1)
    # a subnormal quartile carries too few digits for the fit, and its grid overflows
    floors = np.maximum(exceedances[:, 0], np.finfo(float).tiny)  # (chunk,)
    fittable = exceedances[:, quartile] > floors  # (chunk,)
    # inf as in R's loo, since NaN marks an absent outcome
    khats = np.full(len(fittable), np.inf)  # (chunk,)
    sigmas = np.full(len(fittable), np.nan)  # (chunk,)
    # only the rows that can be fitted enter the fit
    exceedances = exceedances[fittable]  # (fittable, tail)
    quartiles = exceedances[:, quartile]  # (fittable,)
    # the grid of candidate b = -k/σ around 1/x_max (Zhang & Stephens, 2009, eq. 6)
    spread = 1 - np.sqrt(grid_points / (np.arange(1, grid_points + 1, dtype=float) - 0.5))
    grid = spread / (3 * quartiles[:, None]) + 1 / exceedances[:, -1:]  # (fittable, grid)
    # the profile log-likelihood's k at each b (one grid point at a time to bound the memory)
    profile_k = np.empty_like(grid)  # (fittable, grid)
    for point in range(grid_points):
        profile_k[:, point] = np.mean(np.log1p(-grid[:, point, None] * exceedances), axis=1)
    log_likelihoods = tail_draws * (np.log(-grid / profile_k) - profile_k - 1)  # (fittable, grid)
    log_normalizers = _log_sum_exp(log_likelihoods.T)[:, None]  # (fittable, 1)
    posterior = np.exp(log_likelihoods - log_normalizers)  # (fittable, grid)
    # drop the negligible posterior weights and renormalize
    posterior = np.where(posterior >= 10 * np.finfo(float).eps, posterior, 0.0)
    posterior = posterior / posterior.sum(axis=1, keepdims=True)  # (fittable, grid)
    # the posterior mean of b gives k̂ and σ
    b_means = np.sum(grid * posterior, axis=1)  # (fittable,)
    kappas = np.mean(np.log1p(-b_means[:, None] * exceedances), axis=1)  # (fittable,)
    sigmas[fittable] = -kappas / b_means
    # the prior N(0.5, ·) on k̂, worth 10 observations
    kappas = (tail_draws * kappas + 10 * 0.5) / (tail_draws + 10)
    khats[fittable] = np.where(np.isnan(kappas), np.inf, kappas)
    return khats, sigmas  # (chunk,), (chunk,)


# =====================================================================================
# shared steps
# =====================================================================================
# an outcome is absent if its log-likelihood is NaN in every draw (the sums over outcomes skip it)


def _find_present(log_likelihood: np.ndarray) -> np.ndarray:
    """Returns which outcomes are present. Raises if a log-likelihood is NaN in only some draws
    or +inf.
    """
    # fmax skips a NaN, so its largest value is NaN only where every draw is NaN
    largest = np.fmax.reduce(log_likelihood, axis=1)  # (b, n)
    absent = np.isnan(largest)  # (b, n)
    if np.any(np.isnan(np.max(log_likelihood, axis=1)) & ~absent):
        raise ValueError('a log-likelihood is NaN in only some draws')
    if np.any(largest == np.inf):
        raise ValueError('a log-likelihood is +inf')
    return ~absent  # (b, n)


def _measure_log_densities(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    _find_present(log_likelihood)  # for its refusals
    weights_shape = log_likelihood.shape[:-1]
    normalized = normalize_weights(weights, weights_shape)  # (b, s)
    return _log_sum_exp(log_likelihood, normalized)  # (b, n)


# =====================================================================================
# space-efficient log-sum-exp
# =====================================================================================


def _log_sum_exp(
    values: np.ndarray,  # (..., s, n)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) over the s draws on axis -2, or log Σ_s exp(x_s) without
    weights. Runs on chunks of the n columns for memory efficiency. Follows the steps of
    PyTorch's logsumexp.

    See https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/ReduceOps.cpp.
    """
    *leading, s, n = values.shape
    if weights is None:
        weights = np.ones(values.shape[:-1])  # (..., s)
    sums = np.empty((*leading, n))
    # visit each index of the leading axes
    for index in np.ndindex(*leading):
        for chunk in split_chunks(n, s):
            sums[index][chunk] = _sum_chunk(values[index][:, chunk], weights[index])
    return sums  # (..., n)


def _sum_chunk(
    values: np.ndarray,  # (s, chunk)
    weights: np.ndarray,  # (s,)
) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) of each column of a chunk. It shifts each column by its
    largest value, with log Σ_s w_s exp(x_s - max) + max. This way, exp neither over- nor
    underflows.
    """
    kept = weights[:, None] > 0  # (s, 1)
    # find the largest value of the kept draws, or 0 for a column of -inf
    maxima = np.max(values, axis=0, where=kept, initial=-np.inf)  # (chunk,)
    maxima = np.where(np.isinf(maxima), 0.0, maxima)  # (chunk,)
    # shift the values, with -inf for the dropped draws
    shifted = np.where(kept, values - maxima, -np.inf)  # (s, chunk)
    # sum the weighted exponentials, adding the draws in one order whatever the chunk's width
    exponentials = np.exp(shifted, out=shifted)  # (s, chunk)
    sums = np.sum(weights[:, None] * exponentials, axis=0)  # (chunk,)
    # a column of -inf sums to 0, whose log is -inf
    with np.errstate(divide='ignore'):
        return np.log(sums) + maxima  # (chunk,)
