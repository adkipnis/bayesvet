---
status: accepted
date: 2026-12-11
---

# 0003 - Prediction reads the log-likelihood, the draws or their mean

Prediction scores a method's predictive distribution against observed outcomes.
It takes what the caller computes from its model (a pointwise log-likelihood, predictive draws or
a statistic's draws) and returns a score per dataset.
Its three modules split the metrics by what they read.

## Decisions

1. Arrays follow ADR 0001, with the outcomes in place of the parameters:
   - one dataset's pointwise log-likelihood and its predictive draws are (s, n), for s draws of
     n outcomes, and b datasets are (b, s, n).
   - the outcomes are (b, n), and the weights are (b, s), on the natural scale as ADR 0001's
     amendment says.
   - the datasets come first, and each method is scored in a call of its own.
2. NaN marks an absent outcome (e.g. a padded row of a smaller dataset):
   - a NaN outcome marks it for the draws and their mean, and a log-likelihood that is NaN in
     every draw marks it for the log-likelihood.
   - its draws are not read, and it drops out of every mean over outcomes. A dataset without a
     present outcome scores NaN.
   - a log-likelihood that is NaN in only some draws, or +inf, raises. A log-likelihood of -inf
     is a density of 0, which `nll` and `elpd` score. `loo` raises on it in a draw of positive
     weight, as R's loo does, since its importance ratio is infinite.
3. Three modules split the metrics by what they read:
   - `likelihood` reads the pointwise log-likelihood: `nll`, `elpd` and `loo`.
   - `draws` reads the replications or the PIT computed from them: `crps`, `pit`,
     `coverage`, `coverage_error`, `absolute_coverage_error` and `predictive_p_value`.
   - `means` reads the weighted mean of the draws: `rmse`, `r2`, `brier` and `auc`. A point
     prediction enters as one draw, (b, 1, n).
   - each module's docstring says which outcomes its metrics apply to.
4. Every function takes optional weights, and every score comes per dataset:
   - a score averages over the present outcomes, except `elpd`, which sums over them.
   - `pointwise=True` makes `nll`, `elpd`, `crps`, `brier` and `loo` return their scores per
     outcome, (b, n), with NaN for an absent outcome.
   - the PIT and k̂ exist only per outcome, so they come as (b, n).
5. The log predictive comes in two forms:
   - `nll` is the mean over outcomes of -log Σ_s w_s exp(ℓ_si), with w_s = 1/s without weights.
   - `elpd` is the sum over outcomes of log Σ_s w_s exp(ℓ_si).
   - on the outcomes a method was fit to, both read optimistic.
   - both sum the exponentials by a log-sum-exp of BayesVet's own, which follows the steps of
     PyTorch's `logsumexp` on chunks of outcomes. A test holds it to scipy's `logsumexp` up to
     rounding, and `loo` sums by it too.
6. `loo` computes the log predictive by Pareto-smoothed importance sampling leave-one-out
   (PSIS-LOO), with a PSIS of its own that follows the steps of arviz-stats 1.3.3 on chunks of
   outcomes:
   - without weights it smooths the ratio 1 / p(y_i | θ_s), as arviz-stats' `loo` does. With
     weights it smooths the ratio w_s / p(y_i | θ_s) of the caller's weighted posterior, as
     arviz-stats' `loo_approximate_posterior` does with log w as the difference of the target's
     and the proposal's log densities.
   - a test holds it to arviz-stats' numbers up to rounding.
   - weights that PSIS already smoothed are smoothed a second time, and the docstring says so.
   - the relative efficiency r_eff is 1.
   - it returns a frozen dataclass with `nll` (b,), `elpd` (b,) and `khat` (b, n) from one pass.
     It applies no threshold to k̂, and its docstring cites the threshold min(1 - 1/log10 s, 0.7)
     of Vehtari et al. (2024).
   - LOO corrects only the log predictive. The draws' metrics score the draws they get,
     and their docstrings warn that draws for the outcomes a method was fit to read optimistic.
7. The draws' metrics:
   - `crps` is the continuous ranked probability score (CRPS) of the weighted empirical
     distribution, E|X - y| - E|X - X'|/2, by arviz-stats' `loo_score` with the caller's weights
     as log weights and its sign flipped.
   - `pit` is the probability integral transform (PIT): the weighted share of replications below
     the outcome, with a tie broken uniformly at random by the caller's generator. It takes the sums
     of arviz-stats' `loo_pit` on chunks of outcomes and draws the uniforms in `loo_pit`'s order,
     so a test holds it to `loo_pit`'s numbers up to rounding.
   - `coverage(pit, levels)` reads coverage off the PIT per dataset, (b, l), as correctness reads
     it off the ranks (ADR 0002, decision 3). `coverage_error` and `absolute_coverage_error`
     average over the levels 0.50, 0.51, ..., 0.99, (b,).
   - `predictive_p_value` is the share of a statistic's replicated values at or above its
     observed value, a tie counted half.
8. The means' metrics take the predictive mean m_i of each outcome:
   - `brier` is the mean of (m_i - y_i)².
   - `auc` is scikit-learn's `roc_auc_score`, which counts a tie half. A dataset with one class
     gets a NaN AUC.
   - both take outcomes of 0 and 1 only, and any other value raises.
   - `rmse` and `r2` are scikit-learn's `root_mean_squared_error` and `r2_score`. R² takes the
     scored outcomes' mean as its baseline, and its docstring says it is meant for continuous
     outcomes. A dataset with one outcome gets a NaN R².
9. The caller computes every quantity prediction scores:
   - the log-likelihoods (censored ones included), the predictive draws (conditional on drawn
     group effects or marginal over new groups) and the statistics of the outcomes.
   - a model's summaries (e.g. the intraclass correlation and the R² variants of mixed models)
     are derived parameters. The caller computes their draws, and agreement and correctness
     score them.

## Considered options

| question | chosen | rejected |
|---|---|---|
| the datasets' axis | first, one method per call | at -3, methods stacked in front |
| the draws' axis | (b, s, n) | (b, n, s) |
| an absent outcome | NaN | a mask |
| the modules | by what a metric reads | by what it captures, by model class |
| the means' input | draws and weights | point predictions (b, n) |
| scores | per dataset, per outcome on request | per outcome |
| LOO's reach | the log predictive | the draws' metrics too |
| LOO with weights | the weights every function takes | raw log ratios for LOO alone |
| r_eff | 1 | estimated from chains |
| the CRPS's estimator | of the empirical distribution | the fair CRPS |
| ties in the PIT | broken at random | counted half |
| Brier's outcomes | 0 and 1 | binomial proportions |
| the p-value | one-sided | two-sided |
| a model's summaries | computed by the caller | computed in BayesVet |
| PSIS | its own, on chunks of outcomes | arviz-stats' loop over the outcomes |
| the CRPS | arviz-stats' loop over the outcomes | a sort on chunks of outcomes |
| the PIT | its own sums, on chunks of outcomes | arviz-stats' `loo_pit` |
| the log-sum-exp | its own, on chunks of outcomes | scipy's `logsumexp` |
| the draws of the outcomes | `replications` in `crps` and `pit` | `draws` |

1. **The datasets' axis:**
   - Methods differ in their draws, weights and absent values (e.g. 1,000 weighted draws of an
     amortized method vs. 4,000 of NUTS), so they never share one array.
   - ADR 0001 already puts the datasets first, and the arrays take no axis beyond what a caller
     passes.
2. **The draws' axis:**
   - ADR 0001 puts the draws on axis -2 in every array.
   - Each draw yields one replicated dataset, so `draws[i, j]` holds draw j's dataset.
   - loo and brms take the log-likelihood as S × N, and ArviZ stores (chain, draw, observation).
   - The weights match `draws.shape[:-1]`.
3. **An absent outcome:**
   - NaN marks every missing value in BayesVet (ADR 0001), an absent parameter included.
   - A caller with masks converts them with one `np.where`.
4. **The modules:**
   - Each module owns one representation: the log-sum-exp with PSIS, the weighted empirical
     distribution or the predictive mean.
   - Split by what they capture, the proper scores (NLL, CRPS, Brier) would span all three.
   - A split by model class would contradict that BayesVet knows no model.
   - A split by in-sample and held-out outcomes would repeat each formula, since the caller
     decides which outcomes it passes.
5. **The means' input:**
   - The weighting stays in BayesVet, as in correctness.
   - One draw scores a point prediction (e.g. of a method that is not Bayesian).
   - For a binary outcome the draws may be probabilities per draw or replicates of 0 and 1, since
     their means agree. Probabilities give the lower variance.
6. **Scores:**
   - A score per dataset serves a summary over datasets, and a caller that pools folds weighs them
     by their sizes.
   - A paired comparison with a standard error needs scores per outcome, which `pointwise` gives.
   - RMSE, R² and AUC have no score per outcome.
7. **LOO's reach:**
   - Held-out outcomes, or outcomes simulated afresh from the ground truth, need no LOO.
   - LOO-weighted metrics of the draws would need weights per outcome, (b, s, n), beside (b, s).
8. **LOO with weights:**
   - An importance-sampled posterior is its weighted draws, so leaving out an outcome reweights
     draw s by w_s / p(y_i | θ_s).
   - The raw ratios p/q passed as weights are smoothed once, as arviz-stats'
     `loo_approximate_posterior` smooths the log ratios log p - log q. Log ratios as a second
     form of weights would add nothing.
   - Weights that PSIS already smoothed are smoothed twice. A check on a Bayesian linear
     regression with an exact LOO density, over 50 seeds per proposal, measured what that costs.
     On the proposals whose ratios have a Pareto shape below the threshold at 100 and 1,000
     draws, smoothing twice changed the total ELPD by an RMS of at most 0.123 times the RMS error
     of smoothing once.
   - Smoothing twice raised the ELPD slightly, by at most +0.0429 ± 0.0196 (SE), and it moved
     k̂ below the threshold for at most 0.087 of the outcomes.
9. **r_eff:**
   - The arrays carry no chains to estimate it from, and arviz-stats' array functions default to 1.
   - It sets only the length of the smoothed tail.
10. **The CRPS's estimator:**
    - The empirical distribution's CRPS takes weights directly, and the fair CRPS
      (Ferro 2014) has no weighted form.
    - The empirical CRPS exceeds the fair one by E|X - X'|/(2(s - 1)), which shrinks as the
      draws grow.
    - At one draw the CRPS is the absolute error.
11. **Ties in the PIT:**
    - A discrete outcome often ties with its draws.
    - With ties counted half, the PIT of a calibrated discrete prediction is not uniform. With
      ties broken at random it is (Czado, Gneiting and Held 2009).
    - A continuous outcome ties with probability 0, so the generator changes nothing there.
    - The coverage of a discrete outcome is then exact in expectation, where intervals with
      inclusive ends over-cover.
12. **Brier's outcomes:**
    - A binomial outcome's Brier score per trial needs its count of trials, which no function
      takes.
    - An ordinal outcome coded by integers gets the ranked probability score from `crps`.
13. **The p-value:**
    - A p-value near 0 and one near 1 both flag a misfit, and which of them says its direction
      (Gelman et al. 2013).
    - A two-sided p-value loses the direction.
    - A tie counted half keeps the p-value deterministic, since a p-value is read alone.
14. **A model's summaries:**
    - They describe a model and read no outcome. Bayesian R² does not read y at all.
    - An intraclass correlation beyond the Gaussian needs each family's latent residual variance
      (Nakagawa, Johnson and Schielzeth 2017), which is a fact of the likelihood.
    - Survival metrics, in contrast, read only predicted survival curves and censored outcomes,
      so they belong in prediction.
15. **PSIS:**
    - arviz-stats smooths one outcome at a time, in a Python loop over the outcomes, and `loo`
      copied the log-likelihood several times to feed it. In the evaluation of an amortized
      method on 512 datasets at 4,000 draws, PSIS-LOO through arviz-stats took 276.73 s of the
      330.8 s that scoring took.
    - A PSIS of its own runs on chunks of 2^20 values and sorts only the tail of each outcome.
      On 16 datasets of 100 to 2,000 outcomes at 1,000 and 4,000 draws, it ran 3.5 to 7.2 times
      faster than the previous `loo`, in at most 0.26 GB against up to 5.25 GB, and it matched
      its ELPD and k̂ up to rounding
      ([the study](../../experiments/efficiency/efficiency.ipynb)).
    - One chunk takes about 0.09 GB, which exceeds the previous `loo`'s memory only on the
      smallest inputs.
    - Parallel processes would speed up either version, but a caller already runs its datasets
      or problems in parallel, so `loo` runs in one process.
16. **The CRPS:**
    - arviz-stats scores one outcome at a time, in a Python loop over the outcomes, with one sort
      each.
    - A version that sorted chunks of outcomes at once ran only 1.1 to 1.3 times faster on the
      same grid, since the sort takes most of the time in either version.
    - The CRPS therefore stays with arviz-stats.
17. **The PIT:**
    - arviz-stats' `loo_pit` computes every outcome in one pass, but it holds several arrays of
      the input's size, up to 7.30 GB for 1.02 GB of draws.
    - The same sums on chunks of outcomes took at most 0.13 GB, and they ran 3.1 to 5.0 times
      faster.
18. **The log-sum-exp:**
    - scipy's `logsumexp` takes more than ten passes over its input for precision. In `nll` it
      held up to 6.27 GB for a log-likelihood of 1.02 GB.
    - A log-sum-exp after PyTorch's steps on chunks of outcomes held at most 0.26 GB.
    - It clears the study's efficiency bar by its memory. In `nll` it held at most half of
      scipy's memory in every cell, and it ran 1.4 to 1.9 times faster. In `loo` it ran 1.1 times
      faster in no more memory.
19. **The draws of the outcomes:**
    - `crps` and `pit` read only draws of the outcomes, which `replications` names.
    - `means` also reads the conditional means of the outcome given each posterior draw (e.g. the
      probability of a 1), which are no replications, so it keeps `draws`.
