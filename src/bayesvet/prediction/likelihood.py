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
nll    averages the negative log score over a dataset's outcomes
elpd   sums the log score over a dataset's outcomes
Loo    holds the log score of PSIS-LOO and its diagnostic k̂
loo    estimates the log score of each outcome as if it were left out of the fit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from arviz_stats.base import array_stats
from scipy.special import logsumexp

from bayesvet.utils import normalize_weights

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
    return -_average_present(log_densities)  # (b,)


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
    """
    # arviz-stats fits k̂ to the largest ⌊s/5⌋ ratios, which below 30 draws gives a NaN k̂
    draws = log_likelihood.shape[1]
    if draws < 30:
        raise ValueError(f'LOO needs at least 30 draws, not {draws}')
    # PSIS runs on the present outcomes alone, one row of s draws each
    present = _find_present(log_likelihood)  # (b, n)
    datasets, outcomes = np.nonzero(present)  # (present outcomes,)
    rows = log_likelihood[datasets, :, outcomes]  # (present outcomes, s)
    normalized = _normalize(log_likelihood, weights)[datasets]  # (present outcomes, s)
    positive = normalized > 0  # (present outcomes, s)
    # leaving out outcome i reweighs draw s by w_s / p(y_i | θ_s), which a density of 0 makes inf
    if np.any((rows == -np.inf) & positive):
        raise ValueError('a log-likelihood of a draw of positive weight is -inf')
    # the relative efficiency r_eff is 1 in both calls, since the arrays carry no chains
    if weights is None:
        scores, khats, _ = array_stats.loo(
            rows, chain_axis=None, draw_axis=-1
        )  # (present outcomes,)
    else:
        # the weights enter as the target's log density over a proposal of log density 0,
        # and a weight of 0 as the log density -inf, without a warning
        log_targets = np.log(normalized, out=np.full(rows.shape, -np.inf), where=positive)
        log_proposals = np.zeros_like(rows)  # (present outcomes, s)
        # a draw of weight 0 drops out before PSIS: a log-likelihood of 0 in its place keeps its
        # log ratio at -inf, where -inf would give the log ratio inf - inf = NaN
        finite_rows = np.where(positive, rows, 0.0)  # (present outcomes, s)
        scores, khats, _ = array_stats.loo_approximate_posterior(
            finite_rows, log_targets, log_proposals, chain_axis=None, draw_axis=-1
        )  # (present outcomes,)
    log_densities = np.full(present.shape, np.nan)  # (b, n)
    log_densities[datasets, outcomes] = scores
    khat = np.full(present.shape, np.nan)  # (b, n)
    # a k̂ that arviz-stats cannot fit is inf, as in R's loo, so that NaN marks an absent outcome
    khat[datasets, outcomes] = np.where(np.isnan(khats), np.inf, khats)
    if pointwise:
        return Loo(nll=-log_densities, elpd=log_densities, khat=khat)
    return Loo(nll=-_average_present(log_densities), elpd=_sum_present(log_densities), khat=khat)


# =====================================================================================
# shared steps
# =====================================================================================
# an outcome is absent if its log-likelihood is NaN in every draw, and its NaN drops out of
# every sum, so that a dataset without a present outcome scores NaN


def _find_present(log_likelihood: np.ndarray) -> np.ndarray:
    """Returns which outcomes are present, and raises if a log-likelihood is NaN in only some
    draws or +inf, since a failed model yields no score.
    """
    nan = np.isnan(log_likelihood)  # (b, s, n)
    absent = nan.all(axis=1)  # (b, n)
    if np.any(nan.any(axis=1) & ~absent):
        raise ValueError('a log-likelihood is NaN in only some draws')
    if np.any(log_likelihood == np.inf):
        raise ValueError('a log-likelihood is +inf')
    return ~absent  # (b, n)


def _normalize(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    if weights is None:
        return np.full(log_likelihood.shape[:-1], 1 / log_likelihood.shape[1])  # (b, s)
    return normalize_weights(weights, log_likelihood.shape[:-1])  # (b, s)


def _measure_log_densities(log_likelihood: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    _find_present(log_likelihood)
    normalized = _normalize(log_likelihood, weights)  # (b, s)
    # log Σ_s w_s exp(ℓ_si), which skips a draw of weight 0 whatever its log-likelihood
    return logsumexp(log_likelihood, axis=1, b=normalized[:, :, None])  # (b, n)


def _sum_present(log_densities: np.ndarray) -> np.ndarray:
    present = ~np.isnan(log_densities)  # (b, n)
    sums = np.nansum(log_densities, axis=1)  # (b,)
    return np.where(present.any(axis=1), sums, np.nan)  # (b,)


def _average_present(log_densities: np.ndarray) -> np.ndarray:
    counts = np.count_nonzero(~np.isnan(log_densities), axis=1)  # (b,)
    sums = np.nansum(log_densities, axis=1)  # (b,)
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)  # (b,)
