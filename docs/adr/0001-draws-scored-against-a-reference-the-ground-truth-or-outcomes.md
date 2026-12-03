---
status: accepted, amended 2026-12-03
date: 2026-12-01
---

# 0001 - Draws scored against a reference, the ground truth or outcomes

BayesVet scores the draws of a Bayesian method (e.g. Markov chain Monte Carlo (MCMC), variational or amortized inference).
It replaces the comparisons that TabDGP's `fidelity`, MixedBench's posterior metrics and MetaBeta's `evaluation` each wrote for themselves.
Its three panels score the draws against a reference, the ground truth or observed outcomes.
BayesVet takes arrays and returns numbers.
It knows no model, likelihood, prior or pass mark.

## Decisions

1. BayesVet has three panels, each named by what it scores the draws against:
   - agreement scores a method's draws against a reference's draws.
   - correctness scores the calibration and recovery of posteriors against the ground truth over many simulated datasets.
   - prediction scores predictive draws or a pointwise log-likelihood against observed outcomes.
2. BayesVet leaves to its caller what needs the model or the sampler:
   - the caller computes a model's statistics (e.g. the intraclass correlation (ICC) of a generalized linear mixed model (GLMM)), and a posterior predictive check takes the statistic's draws and its observed value.
   - the caller computes the negative log-likelihood of the ground truth, since it needs the method's density and not its draws.
   - ArviZ computes the sampler diagnostics: R-hat, the effective sample size (ESS) and the k̂ of importance weights.
   - a decision panel, which would score a point estimate and its interval, waits until MixedBench scores one.
3. BayesVet is its own repository and imports none of the packages that use it.
4. Arrays are NumPy floats with the draws on axis -2:
   - one posterior is (s, p), for s draws of p parameters, and b datasets are (b, s, p).
   - a missing value is NaN.
   - every function that draws takes the caller's generator.
5. BayesVet depends on numpy, scipy, scikit-learn and arviz-stats, on Python 3.12 or newer.
6. Agreement's metrics are those of [MixedBench's ADR 0005](https://github.com/adkipnis/mixedbench/blob/main/docs/adr/0005-metrics-tracks-opponents.md) (amended 2026-11-19), with their definitions unchanged. Four are computed per parameter:
   - the Wasserstein-1 distance (W1) to the reference, in reference standard deviations (SDs).
   - the mean difference: the method's posterior mean minus the reference's, in reference SDs.
   - the sigma ratio: the method's posterior SD over the reference's.
   - the PIT distance: each reference draw is ranked within the method's draws, which is its probability integral transform (PIT), and the distance is twice the area between the ranks' distribution function and the diagonal. It is 0 for the same shape and 1 for disjoint samples.

   > Amended 2026-12-03 below: the PIT distance leaves the package, so three metrics are computed per parameter.
7. The classifier two-sample test (C2ST) scores the parameters jointly, as TabDGP's `c2st` does (see [sbi's `c2st`](https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py)):
   - each column is ranked over both samples.
   - scikit-learn's random forest runs with its default settings.
   - the statistic is the balanced accuracy over five stratified folds.
8. Two nulls give a score its floor:
   - the chain-split null serves MCMC draws, and the permutation null serves independent draws.
   - the chain-split null scores two of a reference's four chains against the other two and averages over the three splits. The half that holds chain 0 plays the method.
   - the chain-split null of the mean difference is its mean absolute size. The sigma ratio's is its mean absolute logarithm, reported as a ratio of at least 1.
   - the permutation null reruns any two-sample statistic on shuffled sample labels. Its p-value is (k + 1)/(B + 1) for k of B permuted statistics at or above the observed one (see [Phipson and Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).

   > Amended 2026-12-03 below: the half that holds chain 0 plays the candidate, and the permutation null reruns any metric.
9. An experiment in `experiments/` settles the classifier and the PIT distance's form, by the grid and the rules that MixedBench's ADR 0005 fixed before the run.
   Its challengers live in `experiments/`, never in the package.

   > Settled 2026-12-03 below: the forest stays, and the PIT distance leaves the package.
10. The first release is 0.1.0, once the experiment settles the forms. From then on, a change to the numbers a released function returns is a minor release (0.1 to 0.2), and a new function is a patch.

## Considered options

| question | chosen | rejected |
|---|---|---|
| home | its own repository | a MixedBench module |
| reuse | agreement and correctness built here | sbi, BayesFlow or ArviZ as the source |
| model statistics | computed by the caller | computed in BayesVet |
| arrays | NumPy | PyTorch |
| joint metric | C2ST | maximum mean discrepancy (MMD) |
| moments | the mean and the SD | higher moments, correlations |
| null for MCMC draws | the chain split | permutations |
| a consumer's pin | a range of patches | an exact version |

1. **Home:**
   - A MixedBench module would pull MixedBench's data readers (pyreadr, rdata, pyreadstat) into MetaBeta and TabDGP.
2. **Reuse** (checked on 2026-12-01 against sbi 0.27.0, BayesFlow 2.1.1, sbibm 1.1.0 and arviz-stats 1.3.3):
   - No library computes agreement's metrics in these forms (e.g. sbi's C2ST z-scores the columns and scores the plain accuracy on unstratified folds).
   - sbi needs PyTorch, and BayesFlow needs Keras and a Python below 3.14.
   - ArviZ has no two-sample checks and no simulation-based calibration ranks, and it is removing its simultaneous bands.
   - BayesVet adopts scipy's `wasserstein_distance` and arviz-stats' array interface (`psislw`, `pareto_khat`, `loo`) for Pareto-smoothed importance sampling.
3. **Model statistics:**
   - A GLMM's within-group SD or a Poisson deviance belongs to the package that knows the model.
4. **Arrays:**
   - PyTorch would reach every user of MixedBench and TabDGP.
   - The comparisons run on a central processing unit (CPU).
5. **Joint metric:**
   - MMD computes its bandwidth from the pooled draws, so the method moves its own yardstick.
   - MMD's value has no unit a reader knows.
   - MMD adds nothing C2ST does not show (see MixedBench's ADR 0005 and TabDGP's ADR 0008).
6. **Moments:**
   - The mean difference and the sigma ratio already compare the first two moments.
   - C2ST detects broken correlations, and W1 and the PIT distance detect a changed shape.
   - Skewness and kurtosis are noisy on autocorrelated draws.
7. **Null for MCMC draws:**
   - A permutation null treats the draws as exchangeable, but autocorrelated draws are not, so its floor is too low.
   - The permutation null is exact for independent draws (e.g. TabDGP's summary vectors).
8. **A consumer's pin:**
   - MetaBeta installs both BayesVet and MixedBench, so an exact pin in MixedBench would clash with the newer BayesVet that MetaBeta needs.
   - A test in MixedBench that scores fixed draws against stored numbers catches a change instead, including one from scikit-learn's forest.

## Consequences

- **TabDGP:** imports `c2st` and the permutation null.
  - It keeps `distances`, `containment`, `recall` and `precision`, which check a generator and not a posterior.
- **MixedBench:** keeps its scorer, the parameter classes and the frozen nulls.
  - It computes the nulls with BayesVet.
- **MetaBeta:** reads metabeta 0.9.0's `evaluation` for ideas only.
  - Correctness and prediction are written from scratch.

## Amendment 2026-12-03: the experiment settles the forms (#2)

The experiment in [`experiments/forms`](../../experiments/forms/forms.ipynb) scored every problem of MixedBench's suite 1.1 by the grid and rules of MixedBench's ADR 0005.
A metric detected a perturbation on a problem when its score, averaged over the three chain splits, exceeded the largest of its three null scores.
A challenger replaced its default if it led by 10 points of detection rate at some size and trailed by 10 points at none.

1. The random forest stays as C2ST's classifier.
   - sbibm's network detected the permuted columns on at most 4.5 points more of the problems, and it never trailed.
   - On the 333 problems with at most five parameters, the network led by 10.2 to 11.7 points at every share, but the rule reads the suite as a whole.
2. The PIT distance keeps its form, the doubled area, over MetaBeta's five quantiles.
   - The five quantiles led by at most 8.5 points, on a spread inflated by 1.1, and they missed a change confined to the bulk until it moved the draws all the way.
3. The PIT distance leaves the package, so W1, the mean difference and the sigma ratio are the metrics per parameter.
   - On ADR 0005's grid, it led W1 by at most 2.1 points, on the smallest shift, and trailed by up to 21.2 points, on a spread inflated by 1.1.
   - Two more rules took the place of ADR 0005's clause on curves that read more clearly. They were fixed after these results and before their run, and the PIT distance would have stayed on passing either.
   - On a change confined to the bulk, where it weighs the draws most, it led W1 at every size, but by at most 8.7 points.
   - Its floor lay within a factor of 1.5 of its median floor on 73.6% of the suite's parameters and W1's on 81.2%, so a raw PIT distance reads no more alike across parameters.
4. The names follow the glossary: the half that holds chain 0 plays the candidate, and the permutation null reruns any metric.

- **MixedBench:** scores three numbers per parameter instead of four.
- **The PIT distance:** the [`pit-distance`](../../experiments/pit-distance/pit-distance.ipynb) notebook keeps its derivation and reruns at its own commit.
  - Decision 6 called it 0 for the same shape, but it is 0 only for equal distributions.
  - It is symmetric in the two samples up to ties, at least Cliff's delta and equal to it under a pure shift, and it stops at 1 once the samples are disjoint, where W1 keeps growing.
