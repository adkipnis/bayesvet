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

1. Arrays follow ADR 0001, with n outcomes in place of p parameters:
   - the pointwise log-likelihood and the predictive draws are (b, s, n), the outcomes are
     (b, n), and the weights are (b, s).
   - each method is scored in a call of its own.
2. NaN marks an absent outcome:
   - a NaN outcome marks it for `draws` and `means`, and a log-likelihood that is NaN in every
     draw marks it for `likelihood`.
   - its draws are not read, and it drops out of every mean over outcomes. A dataset without a
     present outcome scores NaN.
   - a log-likelihood that is NaN in only some draws, or +inf, raises.
   - a log-likelihood of -inf is a density of 0. `nll` and `elpd` score it, and `loo` raises on it
     in a draw of positive weight, as R's loo does.
3. Three modules split the metrics by what they read:
   - `likelihood` reads the pointwise log-likelihood: `nll`, `elpd` and `loo`.
   - `draws` reads the replications or the PIT computed from them: `crps`, `pit`, `coverage`,
     `coverage_error`, `absolute_coverage_error` and `predictive_p_value`.
   - `means` reads the weighted mean of the draws: `rmse`, `r2`, `brier` and `auc`. A point
     prediction enters as one draw, (b, 1, n).
4. Every function takes optional weights, and every score comes per dataset:
   - a score averages over the present outcomes, but `elpd` sums over them.
   - `pointwise=True` makes `nll`, `elpd`, `crps`, `brier` and `loo` return a score per outcome,
     (b, n), with NaN for an absent outcome.
   - the PIT and k̂ come only per outcome.
5. The log predictive of an outcome is the log of its likelihood averaged over the draws:
   - `nll` averages its negative over the outcomes, and `elpd` sums it.
   - both are optimistic in-sample.
   - both sum the likelihoods by a log-sum-exp that follows the steps of PyTorch's `logsumexp`
     but runs on chunks of outcomes, and so does `loo`.
6. `loo` computes the log predictive by Pareto-smoothed importance sampling leave-one-out
   (PSIS-LOO), with a PSIS that follows the steps of arviz-stats 1.3.3 but runs on chunks of
   outcomes:
   - without weights it smooths the ratio 1/p(y_i | θ_s), as arviz-stats' `loo` does.
   - with weights it smooths the ratio w_s/p(y_i | θ_s), as arviz-stats'
     `loo_approximate_posterior` does. Weights that PSIS already smoothed are thus smoothed twice.
   - the relative efficiency r_eff is 1.
   - it returns `nll`, `elpd` and `khat` from one pass.
   - it applies no threshold to k̂. Vehtari et al. (2024) recommend a k̂ below
     min(1 - 1/log10 s, 0.7).
   - LOO corrects only the log predictive, and the metrics of `draws` and `means` stay optimistic
     in-sample.
7. The metrics of `draws`:
   - `crps` is the continuous ranked probability score (CRPS) of the weighted replications,
     E|X - y| - E|X - X'|/2. It wraps arviz-stats' `loo_score`.
   - `pit` is the probability integral transform (PIT), i.e. the weighted share of replications
     below the outcome. The caller's generator breaks ties uniformly at random. It follows the
     steps of arviz-stats' `loo_pit` but runs on chunks of outcomes.
   - `coverage` reads coverage off the PIT, as correctness reads it off the ranks (ADR 0002).
     `coverage_error` and `absolute_coverage_error` average over the levels 0.50, 0.51, ..., 0.99.
   - `predictive_p_value` is the weighted share of a statistic's replicated values at or above its
     observed value (a tie counted half).
8. The metrics of `means` score the predictive mean m_i of each outcome:
   - `rmse`, `r2` and `auc` wrap scikit-learn's metrics, one dataset at a time. R² takes the mean
     of the scored outcomes as its baseline.
   - `brier` is the mean of (m_i - y_i)².
   - `brier` and `auc` take outcomes of 0 and 1 only, and any other value raises.
   - a dataset with one class gets a NaN AUC, and a dataset with one outcome gets a NaN R².
9. The caller computes every quantity prediction scores:
   - the log-likelihoods (censored ones included), the predictive draws (e.g. conditional on drawn
     group effects or marginal over new groups) and the statistics.
   - a model's summaries (e.g. the intraclass correlation of a mixed model) are derived
     parameters. Agreement and correctness score their draws.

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
   - ADR 0001 already puts the datasets first.
2. **The draws' axis:**
   - ADR 0001 puts the draws on axis -2, and R's loo takes the log-likelihood as S × N too.
   - Each draw yields one replicated dataset, so `draws[i, j]` holds draw j's dataset.
3. **An absent outcome:**
   - NaN marks every missing value in BayesVet (ADR 0001), and a caller converts a mask with one
     `np.where`.
4. **The modules:**
   - Each module owns one representation: the log-sum-exp with PSIS, the weighted empirical
     distribution or the predictive mean.
   - A split by what a metric captures would spread the proper scores (NLL, CRPS, Brier) over all
     three modules.
   - A split by model class would contradict that BayesVet knows no model.
   - A split by in-sample and held-out outcomes would repeat each formula, since the caller
     decides which outcomes it passes.
5. **The means' input:**
   - The weighting stays in BayesVet, as in correctness.
   - One draw scores a point prediction (e.g. of a method that is not Bayesian).
   - The draws may be replications or the conditional means of the outcome given each posterior
     draw (e.g. the probability of a 1). Both estimate the same mean, but the conditional means
     are less noisy.
6. **Scores:**
   - A score per dataset serves a summary over datasets, and a caller that pools folds weights
     them by their sizes.
   - A paired comparison with a standard error needs scores per outcome, which `pointwise` gives.
   - RMSE, R² and AUC have no score per outcome.
7. **LOO's reach:**
   - Held-out outcomes, or outcomes simulated afresh from the ground truth, need no LOO.
   - LOO-weighted metrics of the draws would need weights per outcome, (b, s, n).
8. **LOO with weights:**
   - An importance-sampled posterior is its weighted draws, so leaving out outcome i reweights
     draw s by w_s/p(y_i | θ_s).
   - Raw ratios p/q as weights are smoothed once, as arviz-stats' `loo_approximate_posterior`
     smooths log p - log q. Log ratios as a second form of weights would add nothing.
   - Weights that PSIS already smoothed are smoothed twice. A check on a Bayesian linear
     regression with an exact LOO density measured the cost, over 50 seeds per proposal at 100
     and 1,000 draws. On the proposals whose ratios have a Pareto shape below the threshold,
     smoothing twice changed the total ELPD by an RMS of at most 0.123 times the RMS error of
     smoothing once.
   - Smoothing twice raised the ELPD by at most +0.0429 ± 0.0196 (SE), and it moved k̂ below the
     threshold for at most 0.087 of the outcomes.
9. **r_eff:**
   - The arrays carry no chains to estimate it from, and arviz-stats' array functions default to 1.
   - It sets only the length of the smoothed tail.
10. **The CRPS's estimator:**
    - The CRPS of the empirical distribution takes weights directly, and the fair CRPS
      (Ferro 2014) has no weighted form.
    - It exceeds the fair CRPS by E|X - X'|/(2(s - 1)), which shrinks as s grows.
    - At one draw it is the absolute error.
11. **Ties in the PIT:**
    - A discrete outcome often ties with its replications.
    - With ties broken at random, the PIT of a calibrated discrete prediction is uniform (Czado,
      Gneiting and Held 2009). With ties counted half, it is not.
    - The coverage of a discrete outcome is then exact in expectation, where intervals with
      inclusive ends over-cover.
12. **Brier's outcomes:**
    - A binomial outcome's Brier score per trial needs its count of trials, which no function
      takes.
    - An ordinal outcome coded by integers gets the ranked probability score from `crps`.
13. **The p-value:**
    - A p-value near 0 and one near 1 both flag a misfit, and which of them says its direction
      (Gelman et al. 2013). A two-sided p-value loses the direction.
    - A tie counted half keeps the p-value deterministic, since a p-value is read alone.
14. **A model's summaries:**
    - They describe a model and read no outcome (e.g. Bayesian R² does not read y).
    - An intraclass correlation beyond the Gaussian needs each family's latent residual variance
      (Nakagawa, Johnson and Schielzeth 2017), which is a fact of the likelihood.
    - Survival metrics, in contrast, read only predicted survival curves and censored outcomes,
      so they belong in prediction.
15. **PSIS:**
    - arviz-stats smooths one outcome at a time in a Python loop, and the previous `loo` copied
      the log-likelihood several times to feed it. In one evaluation of an amortized method on
      512 datasets at 4,000 draws, PSIS-LOO took 276.73 s of the 330.8 s that scoring took.
    - BayesVet's PSIS runs on chunks of 2^20 values and sorts only the tail of each outcome. On 16
      datasets of 100 to 2,000 outcomes at 1,000 and 4,000 draws, it ran 3.5 to 7.2 times faster,
      in at most 0.26 GB against up to 5.25 GB (see the
      [efficiency study](../../experiments/efficiency/efficiency.ipynb)).
    - One chunk takes about 0.09 GB, which exceeds the previous `loo`'s memory only on the
      smallest inputs.
    - A caller already runs its datasets in parallel, so `loo` runs in one process.
16. **The CRPS:**
    - A version on chunks of outcomes ran only 1.1 to 1.3 times faster than arviz-stats' loop over
      the outcomes, since sorting takes most of the time in either version.
17. **The PIT:**
    - arviz-stats' `loo_pit` holds several arrays of the input's size, up to 7.30 GB for 1.02 GB
      of replications.
    - The same sums on chunks of outcomes took at most 0.13 GB, and they ran 3.1 to 5.0 times
      faster.
18. **The log-sum-exp:**
    - scipy's `logsumexp` takes more than ten passes over its input for precision. In `nll` it
      held up to 6.27 GB for a log-likelihood of 1.02 GB.
    - In `nll`, the log-sum-exp after PyTorch's steps held at most 0.26 GB and at most half of
      scipy's memory in every cell. It ran 1.4 to 1.9 times faster.
    - In `loo` it ran 1.1 times faster in no more memory.
19. **The draws of the outcomes:**
    - `crps` and `pit` read only replications, which their argument names.
    - `means` also reads conditional means (option 5), so it keeps `draws`.

## Amendment 2026-12-24: the in-sample sum named lpd

- **Decision:** `lpd` replaces `elpd` for the sum of the log predictive over the outcomes used for
  fitting, from 0.7.0 on and without an alias. `Loo.elpd` keeps its name.
- **Why:** Vehtari et al. (2017) call this sum the log pointwise predictive density (lpd). They
  keep the expected log predictive density (elpd) for new outcomes, which `loo` estimates.
