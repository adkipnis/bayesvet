"""likelihood.py defines functions to score a predictive distribution by the density it gives the
observed outcomes.

The log score is the log of the predictive density at an observed outcome, i.e. the outcome's
likelihood averaged over the posterior draws. It fits any outcome a likelihood describes, whether
continuous, discrete or censored.

On the outcomes a method was fit to, the log score reads optimistic, since each outcome informed the
draws that predict it. Leave-one-out cross-validation (LOO) scores each outcome under the posterior
fit without it. Pareto-smoothed importance sampling (PSIS) approximates that posterior by
reweighing the draws, instead of refitting the method once per outcome (Vehtari et al., 2017).

contents:
---------
nll           averages the negative log score over a dataset's outcomes
elpd          sums the log score over a dataset's outcomes
Loo           holds the log score of PSIS-LOO and its diagnostic k̂
loo           estimates the log score of each outcome as if it were left out of the fit
log_sum_exp   sums exponentials over the draws on a log scale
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
)

# =====================================================================================
# the log score
# =====================================================================================


def nll(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """The negative log predictive density (NLL), averaged over a dataset's outcomes.
    It falls as the prediction gives the outcomes more density, and it is +inf if the prediction
    gives an outcome a density of 0.
    On the outcomes a method was fit to it reads optimistic, which `loo` corrects.
    """
    log_densities = _measure_log_densities(log_likelihood, weights)  # (b, n)
    if pointwise:
        return -log_densities  # (b, n)
    return -average_present(log_densities)  # (b,)


def elpd(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> np.ndarray:
    """The expected log predictive density (ELPD), summed over a dataset's outcomes, as the
    literature on LOO reports it.
    It differs from the NLL in being a sum with the opposite sign, so it is -inf if the prediction
    gives an outcome a density of 0.
    On the outcomes a method was fit to it reads optimistic, which `loo` corrects.
    """
    log_densities = _measure_log_densities(log_likelihood, weights)  # (b, n)
    if pointwise:
        return log_densities  # (b, n)
    return _sum_present(log_densities)  # (b,)


# =====================================================================================
# leave-one-out
# =====================================================================================


@dataclass(frozen=True)
class Loo:
    """The log score of PSIS-LOO and its diagnostic, from one pass.
    - nll, elpd: as `nll` and `elpd` define them, for each outcome left out of the fit
    - khat: the shape of the Pareto tail fitted to an outcome's largest importance weights,
      high where a few draws dominate and the score cannot be trusted
    """

    nll: np.ndarray  # (b,), or (b, n) per outcome
    elpd: np.ndarray  # (b,), or (b, n) per outcome
    khat: np.ndarray  # (b, n)


def loo(
    log_likelihood: np.ndarray,  # (b, s, n)
    weights: np.ndarray | None = None,  # (b, s)
    pointwise: bool = False,
) -> Loo:
    """The log score of each outcome as if it were left out of the fit, by PSIS-LOO.
    Leaving an outcome out reweighs each draw by the inverse of its likelihood, and PSIS replaces
    the largest of these weights by the quantiles of a Pareto tail fitted to them.
    It applies no threshold to the tail's shape k̂, but Vehtari et al. (2024) trust a k̂ below
    min(1 - 1/log10 s, 0.7). A k̂ that PSIS cannot fit is inf.
    The caller's weights multiply the new ones, so weights that PSIS already smoothed are smoothed
    a second time, which lowers k̂ slightly. The raw importance ratios as weights are smoothed
    once.
    PSIS follows the steps of arviz-stats 1.3.3, which loops over the outcomes in Python, on
    chunks of outcomes, so that its memory does not grow with the input
    (https://github.com/arviz-devs/arviz-stats/blob/v1.3.3/src/arviz_stats/base/diagnostics.py).
    """
    # the Pareto fit reads the largest ⌊s/5⌋ ratios, which below 30 draws gives a NaN k̂
    draws = log_likelihood.shape[1]
    if draws < 30:
        raise ValueError(f'LOO needs at least 30 draws, not {draws}')
    # PSIS runs on the present outcomes alone, one row of s draws each
    present = _find_present(log_likelihood)  # (b, n)
    datasets, outcomes = np.nonzero(present)  # (present outcomes,)
    # the weights enter as log weights less their largest, as arviz-stats corrects the ratios
    # of an approximate posterior
    log_weights = log_normalize_weights(weights, log_likelihood.shape[:-1])  # (b, s)
    corrections = log_weights - log_weights.max(axis=1, keepdims=True)  # (b, s)
    scores = np.empty(len(datasets))  # (present outcomes,)
    khats = np.empty(len(datasets))  # (present outcomes,)
    for chunk in split_chunks(len(datasets), draws):
        rows = log_likelihood[datasets[chunk], :, outcomes[chunk]]  # (chunk, s)
        row_corrections = corrections[datasets[chunk]]  # (chunk, s)
        scores[chunk], khats[chunk] = _score_rows(rows, row_corrections)
    log_densities = np.full(present.shape, np.nan)  # (b, n)
    log_densities[datasets, outcomes] = scores
    khat = np.full(present.shape, np.nan)  # (b, n)
    # a k̂ that PSIS cannot fit is inf, as in R's loo, so that NaN marks an absent outcome
    khat[datasets, outcomes] = np.where(np.isnan(khats), np.inf, khats)
    if pointwise:
        return Loo(nll=-log_densities, elpd=log_densities, khat=khat)
    return Loo(nll=-average_present(log_densities), elpd=_sum_present(log_densities), khat=khat)


# -------------------------------------------------------------------------------------
# log ratios -> Pareto tail -> log score
# -------------------------------------------------------------------------------------


def _score_rows(rows: np.ndarray, corrections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the log score and k̂ of each row of a chunk, from its log-likelihood and the
    corrections of its draws' weights.
    """
    positive = corrections > -np.inf  # (chunk, s)
    # leaving out outcome i reweighs draw s by w_s / p(y_i | θ_s), which a density of 0 makes inf
    if np.any((rows == -np.inf) & positive):
        raise ValueError('a log-likelihood of a draw of positive weight is -inf')
    # a draw of weight 0 drops out before PSIS: a log-likelihood of 0 in its place keeps its
    # log ratio at -inf, where -inf would give the log ratio inf - inf = NaN
    rows = np.where(positive, rows, 0.0)  # (chunk, s)
    log_ratios = corrections - rows  # (chunk, s)
    log_ratios -= log_ratios.max(axis=1, keepdims=True)
    khats = _smooth_tails(log_ratios)  # (chunk,)
    # PSIS caps the tail at the largest log ratio, 0, so the log sum of the weights needs no
    # shift to stay finite
    log_sums = np.log(np.sum(np.exp(log_ratios), axis=1))  # (chunk,)
    log_scores = log_sum_exp((log_ratios + rows).T) - log_sums  # (chunk,)
    return log_scores, khats  # (chunk,), (chunk,)


def _smooth_tails(log_ratios: np.ndarray) -> np.ndarray:
    """Replaces the largest log ratios of each row, in place, by the quantiles of a Pareto tail
    fitted to them, and returns its k̂, NaN where the tail cannot be fitted.
    """
    draws = log_ratios.shape[1]
    # the tail's length at r_eff = 1 (Vehtari et al., 2024, appendix G)
    tail_draws = math.floor(3 * math.sqrt(draws)) if draws > 225 else math.floor(draws / 5)
    # the tail and the largest ratio below it, sorted, after a partial sort of each row
    cut = draws - tail_draws - 1
    top_order = np.argpartition(log_ratios, cut, axis=1)[:, cut:]  # (chunk, tail + 1)
    top = np.take_along_axis(log_ratios, top_order, axis=1)  # (chunk, tail + 1)
    ranks = np.argsort(top, axis=1)  # (chunk, tail + 1)
    top = np.take_along_axis(top, ranks, axis=1)  # (chunk, tail + 1)
    tail_order = np.take_along_axis(top_order, ranks, axis=1)[:, 1:]  # (chunk, tail)
    cutoffs = top[:, :1]  # (chunk, 1)
    tail = top[:, 1:]  # (chunk, tail)
    maxima = tail[:, -1:]  # (chunk, 1)
    if np.any(np.abs(maxima[:, 0] - tail[:, 0]) < np.finfo(float).tiny):
        raise ValueError('All tail values are the same')
    exceedances = np.exp(tail) - np.exp(cutoffs)  # (chunk, tail)
    khats, sigmas = _fit_pareto(exceedances)  # (chunk,)
    probabilities = np.arange(0.5, tail_draws) / tail_draws  # (tail,)
    # a row without a finite k̂ keeps its tail, and placeholders of 1 spare it the arithmetic
    fitted = np.isfinite(khats)[:, None]  # (chunk, 1)
    kappas = np.where(fitted, khats[:, None], 1.0)  # (chunk, 1)
    scales = np.where(fitted, sigmas[:, None], 1.0)  # (chunk, 1)
    # the Pareto tail's quantiles at the tail's midpoints, capped at its largest ratio;
    # sigma > 0 holds for every fitted tail, and k̂ is never exactly 0
    quantiles = (
        np.exp(cutoffs) + scales * np.expm1(-kappas * np.log1p(-probabilities)) / kappas
    )  # (chunk, tail)
    smoothed = np.minimum(np.log(quantiles), maxima)  # (chunk, tail)
    np.put_along_axis(log_ratios, tail_order, np.where(fitted, smoothed, tail), axis=1)
    return khats  # (chunk,)


def _fit_pareto(exceedances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the shape k̂ and scale σ of a generalized Pareto distribution fitted to each row's
    sorted exceedances, by the empirical Bayes estimate of Zhang & Stephens (2009) with the prior
    on k̂ of Vehtari et al. (2024).
    A row whose first quartile equals its minimum gets NaN, and one whose fit fails k̂ = inf.
    """
    tail_draws = exceedances.shape[1]
    grid_points = 30 + int(tail_draws**0.5)
    quartiles = exceedances[:, int((tail_draws / 4 + 0.5) - 1)]  # (chunk,)
    fittable = quartiles > exceedances[:, 0]  # (chunk,)
    quartiles = np.where(fittable, quartiles, 1.0)
    # the grid of candidate b = -k/σ around 1/x_max (Zhang & Stephens, 2009, eq. 6)
    spread = 1 - np.sqrt(grid_points / (np.arange(1, grid_points + 1, dtype=float) - 0.5))
    grid = spread / (3 * quartiles[:, None]) + 1 / exceedances[:, -1:]  # (chunk, grid)
    # the profile log-likelihood's k at each b, one grid point at a time to bound the memory
    profile_k = np.empty_like(grid)  # (chunk, grid)
    for point in range(grid_points):
        profile_k[:, point] = np.mean(np.log1p(-grid[:, point, None] * exceedances), axis=1)
    log_likelihoods = tail_draws * (np.log(-grid / profile_k) - profile_k - 1)  # (chunk, grid)
    log_normalizers = log_sum_exp(log_likelihoods.T)[:, None]  # (chunk, 1)
    posterior = np.exp(log_likelihoods - log_normalizers)  # (chunk, grid)
    posterior = np.where(posterior >= 10 * np.finfo(float).eps, posterior, 0.0)
    posterior = posterior / posterior.sum(axis=1, keepdims=True)  # (chunk, grid)
    b_means = np.sum(grid * posterior, axis=1)  # (chunk,)
    kappas = np.mean(np.log1p(-b_means[:, None] * exceedances), axis=1)  # (chunk,)
    sigmas = -kappas / b_means  # (chunk,)
    # the prior N(0.5, ·) on k̂, worth 10 observations
    kappas = (tail_draws * kappas + 10 * 0.5) / (tail_draws + 10)
    kappas = np.where(np.isnan(kappas), np.inf, kappas)
    khats = np.where(fittable, kappas, np.nan)  # (chunk,)
    return khats, np.where(fittable, sigmas, np.nan)  # (chunk,), (chunk,)


# =====================================================================================
# shared steps
# =====================================================================================
# an outcome is absent if its log-likelihood is NaN in every draw, and its NaN drops out of
# every sum, so that a dataset without a present outcome scores NaN


def _find_present(log_likelihood: np.ndarray) -> np.ndarray:
    """Returns which outcomes are present, and raises if a log-likelihood is NaN in only some
    draws or +inf, since a failed model yields no score.
    """
    # fmax skips a NaN, so its largest value is NaN only where every draw is NaN, and max's is NaN
    # where any draw is
    largest = np.fmax.reduce(log_likelihood, axis=1)  # (b, n)
    absent = np.isnan(largest)  # (b, n)
    if np.any(np.isnan(np.max(log_likelihood, axis=1)) & ~absent):
        raise ValueError('a log-likelihood is NaN in only some draws')
    if np.any(largest == np.inf):
        raise ValueError('a log-likelihood is +inf')
    return ~absent  # (b, n)


def _measure_log_densities(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    _find_present(log_likelihood)
    normalized = normalize_weights(weights, log_likelihood.shape[:-1])  # (b, s)
    # log Σ_s w_s exp(ℓ_si), which skips a draw of weight 0 whatever its log-likelihood
    return log_sum_exp(log_likelihood, normalized)  # (b, n)


def _sum_present(log_densities: np.ndarray) -> np.ndarray:
    present = ~np.isnan(log_densities)  # (b, n)
    sums = np.nansum(log_densities, axis=1)  # (b,)
    return np.where(present.any(axis=1), sums, np.nan)  # (b,)


# =====================================================================================
# the log-sum-exp
# =====================================================================================


def log_sum_exp(
    values: np.ndarray,  # (..., s, k)
    weights: np.ndarray | None = None,  # (..., s)
) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) over the s draws on axis -2, or log Σ_s exp(x_s) without
    weights, on chunks of the k columns. A draw of weight 0 drops out, whatever its value.
    It follows the steps of PyTorch's logsumexp, which shifts the values by their largest, so
    that exp neither overflows nor underflows wholesale
    (https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/ReduceOps.cpp).
    """
    draws, columns = values.shape[-2:]
    blocks = values.reshape(-1, draws, columns)  # (blocks, s, k)
    if weights is None:
        block_weights = np.ones((len(blocks), draws))  # (blocks, s)
    else:
        block_weights = weights.reshape(-1, draws)  # (blocks, s)
    sums = np.empty((len(blocks), columns))  # (blocks, k)
    for block in range(len(blocks)):
        for chunk in split_chunks(columns, draws):
            sums[block, chunk] = _sum_chunk(blocks[block, :, chunk], block_weights[block])
    return sums.reshape(*values.shape[:-2], columns)  # (..., k)


def _sum_chunk(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns log Σ_s w_s exp(x_s) of each column of a chunk, (s, chunk), from the weights of its
    s draws.
    """
    positive = weights[:, None] > 0  # (s, 1)
    maxima = np.max(values, axis=0, where=positive, initial=-np.inf)  # (chunk,)
    # a column without a finite value shifts by 0, so that a column of -inf gives log 0 = -inf
    maxima = np.where(np.isinf(maxima), 0.0, maxima)  # (chunk,)
    # a draw of weight 0 drops out even where exp would overflow, which gives inf · 0 = NaN
    shifted = np.where(positive, values - maxima, -np.inf)  # (s, chunk)
    exponentials = np.exp(shifted, out=shifted)  # (s, chunk)
    # a sum over the draws adds them in one order whatever the chunk's width
    sums = np.sum(weights[:, None] * exponentials, axis=0)  # (chunk,)
    with np.errstate(divide='ignore'):
        return np.log(sums) + maxima  # (chunk,)
