---
status: accepted, amended 2026-12-07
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

   > Amended 2026-12-07 below: the PIT distance leaves the package, so three metrics are computed per parameter.
7. The classifier two-sample test (C2ST) scores the parameters jointly, as TabDGP's `c2st` does (see [sbi's `c2st`](https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py)):
   - each column is ranked over both samples.
   - scikit-learn's random forest runs with its default settings.
   - the statistic is the balanced accuracy over five stratified folds.

   > Amended 2026-12-07 below: the statistic is the AUC, two multilayer perceptrons join the forest as options, and a missing draw ties below every observed one.
8. Two nulls give a score its floor:
   - the chain-split null serves MCMC draws, and the permutation null serves independent draws.
   - the chain-split null scores two of a reference's four chains against the other two and averages over the three splits. The half that holds chain 0 plays the method.
   - the chain-split null of the mean difference is its mean absolute size. The sigma ratio's is its mean absolute logarithm, reported as a ratio of at least 1.
   - the permutation null reruns any two-sample statistic on shuffled sample labels. Its p-value is (k + 1)/(B + 1) for k of B permuted statistics at or above the observed one (see [Phipson and Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).

   > Amended 2026-12-07 below: the half that holds chain 0 plays the candidate, and the permutation null reruns any metric.
9. An experiment in `experiments/` settles the classifier and the PIT distance's form, by the grid and the rules that MixedBench's ADR 0005 fixed before the run.
   Its challengers live in `experiments/`, never in the package.

   > Settled 2026-12-07 below: one rule for both methods of a pair replaced ADR 0005's, all three classifiers stay, and the PIT distance leaves the package.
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

## Amendment 2026-12-07: the experiment settles the forms (#2)

The experiment in [`experiments/forms`](../../experiments/forms/forms.ipynb) scored the 1,000 problems of MixedBench's suite 1.1.
On each problem, two of the reference's four chains played the candidate and the other two the reference, in each of the three ways to split them.
Twelve changes, each at six doubling sizes, changed the candidate half in a known way: a shift, an inflated or deflated spread, a flatter or sharper bulk, heavier or lighter tails, skew, permuted rows, shrunk correlations, a Gaussian copula and a stuck chain.
A method detected a change on a problem when its score, averaged over the three splits, exceeded the largest of its three null scores.
A first version (c457ddf) held each challenger to a harsher bar than its default, so this version holds both methods of a pair to one rule.
One method of a pair is better when the lower end of the 95% bootstrap interval of their difference in detection rate reaches a margin of 5 points.
The two are equivalent when the interval lies within 5 points of zero.
A method stays if it is better than every rival on at least one change, in the whole suite or in a bin of the number of parameters p (2-5, 6-15, 16-198).
A classifier's win counts only where its median CPU time lies within 10 times the cheapest classifier's.

1. C2ST scores the area under the receiver operating characteristic curve (AUC), averaged over five stratified folds, instead of the balanced accuracy.
   - A weak classifier lowers the AUC less than the accuracy (see [Bansal, Chen and Scott 2026](https://arxiv.org/abs/2507.17026)).
   - Like the balanced accuracy, the AUC is 0.5 for a classifier that cannot tell the samples apart, at any sizes.
2. C2ST takes a `classifier` argument with three options, and the random forest is the default.
   - `forest`, scikit-learn's random forest (RF-C2ST), is best on an inflated spread, a flatter or sharper bulk, heavier or lighter tails and skew in the suite, on a deflated spread for p 6-15 and 16-198, and on a stuck chain for p 2-5.
   - `mlp`, sbibm 1.1.0's multilayer perceptron (MLP-C2ST), is best on permuted rows, shrunk correlations and the copula for p 2-5.
   - `mlp_early`, BayesFlow 2.1.1's multilayer perceptron with early stopping, is best on a shift in the suite and for p 6-15.
   - Their wins split by change and not by p, so a fixed switch by p would lose some of them.
3. `mlp` costs more than 10 times the forest beyond five parameters, so its wins there do not count.

   | median CPU seconds | `forest` | `mlp` | `mlp_early` |
   |---|---|---|---|
   | suite | 5.5 | 93.5 | 8.1 |
   | p 2-5 | 5.1 | 10.2 | 5.1 |
   | p 6-15 | 5.7 | 188.6 | 9.2 |
   | p 16-198 | 8.6 | 403.9 | 33.6 |

4. Both perceptrons weigh each draw by the inverse of its sample's size, so the candidate and the reference count alike.
   - `mlp_early` stops once its accuracy on held-out draws stalls, and at unequal sizes a guess of the larger sample already reaches that accuracy.
   - At 1,000 candidate and 600 reference draws, with the reference shifted by 0.5 SD, its AUC was 0.463 without the weights and 0.617 with them.
   - At equal sizes, as in the experiment, every weight is 1, and the perceptrons' numbers do not change.
   - The forest stays unweighted, since its fully grown trees learn at any sizes.
5. A missing draw ties below every observed draw of its parameter, instead of taking the value -1 below the ranks.
   - The tie gives the same ranks as a fill below every value.
   - The value -1 left a gap below the ranks, which moved the forest's probabilities on held-out draws, so the AUC read it differently from a fill below every value.
6. The PIT distance leaves the package, so W1, the mean difference and the sigma ratio are the metrics per parameter.
   - The PIT distance is better than W1 on no change, in the suite or in any subgroup.
   - W1 is better than the PIT distance on an inflated or deflated spread, a flatter bulk, lighter tails and skew in the suite, and on heavier tails for p 16-198.
   - The sigma ratio is better than both on an inflated and on a deflated spread, in the suite and in every subgroup.
   - The mean difference is equivalent to both on a shift and better than neither on any change.
7. At the smallest sizes, `mlp` detects about 3 points more often than the forest where nothing visible changed (on the copula at 1/32, 9.0% vs 5.6%).
   This lies under the margin, and every cell behind a perceptron's win has the winner at 30.3% or more.
8. The names follow the glossary: the half that holds chain 0 plays the candidate, and the permutation null reruns any metric.

`agreement`'s module docstring names the metric and the C2ST to read for each difference.

- **MixedBench:** scores three numbers per parameter instead of four, and C2ST's AUC.
- **TabDGP:** its `fidelity.c2st` scores the balanced accuracy, so moving to BayesVet's `c2st` changes its statistic to the AUC.
  - Its permutation p-values keep their meaning.
- **The PIT distance:** the [`pit-distance`](../../experiments/pit-distance/pit-distance.ipynb) notebook keeps its derivation and reruns at its own commit.
  - Decision 6 called it 0 for the same shape, but it is 0 only for equal distributions.
  - It is symmetric in the two samples up to ties, at least Cliff's delta and equal to it under a pure shift, and it stops at 1 once the samples are disjoint, where W1 keeps growing.

### Verdicts

Each cell names the method that is better on the change in that subgroup, or reads equivalent or inconclusive.
The subgroups are the parameter classes for the metrics per parameter and the bins of p for every method.

**The PIT distance vs W1**

| change | suite | fixed effects | SDs | correlations | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|---|---|---|
| shift | equivalent | equivalent | equivalent | inconclusive | inconclusive | equivalent | equivalent |
| inflate | W1 | W1 | W1 | W1 | W1 | W1 | W1 |
| deflate | W1 | W1 | W1 | inconclusive | W1 | W1 | W1 |
| flatten | W1 | W1 | W1 | inconclusive | inconclusive | W1 | W1 |
| sharpen | equivalent | equivalent | equivalent | inconclusive | equivalent | equivalent | inconclusive |
| heavier | inconclusive | inconclusive | inconclusive | inconclusive | equivalent | inconclusive | W1 |
| lighter | W1 | W1 | W1 | W1 | W1 | W1 | W1 |
| skew | W1 | W1 | W1 | inconclusive | inconclusive | W1 | W1 |
| stuck | equivalent | equivalent | equivalent | inconclusive | equivalent | equivalent | equivalent |

**`forest` vs `mlp`**

| change | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| shift | equivalent | mlp | inconclusive | inconclusive |
| inflate | forest | inconclusive | forest | inconclusive |
| deflate | inconclusive | inconclusive | forest | forest |
| flatten | forest | forest | forest | forest |
| sharpen | forest | inconclusive | forest | forest |
| heavier | forest | inconclusive | forest | forest |
| lighter | forest | forest | forest | forest |
| skew | forest | forest | forest | forest |
| permute | mlp | mlp | mlp | inconclusive |
| shrink | mlp | mlp | mlp | mlp |
| copula | mlp | mlp | mlp | mlp |
| stuck | inconclusive | forest | inconclusive | inconclusive |

**`forest` vs `mlp_early`**

| change | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| shift | mlp_early | mlp_early | mlp_early | inconclusive |
| inflate | forest | forest | forest | forest |
| deflate | forest | forest | forest | forest |
| flatten | forest | forest | forest | forest |
| sharpen | forest | forest | forest | forest |
| heavier | forest | forest | forest | forest |
| lighter | forest | forest | forest | forest |
| skew | forest | forest | forest | forest |
| permute | forest | inconclusive | forest | inconclusive |
| shrink | forest | forest | forest | inconclusive |
| copula | forest | forest | forest | mlp_early |
| stuck | forest | forest | forest | inconclusive |

**`mlp` vs `mlp_early`**

| change | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| shift | mlp_early | inconclusive | mlp_early | inconclusive |
| inflate | mlp | mlp | mlp | inconclusive |
| deflate | mlp | mlp | mlp | inconclusive |
| flatten | mlp | mlp | mlp | mlp |
| sharpen | mlp | mlp | mlp | inconclusive |
| heavier | mlp | mlp | mlp | inconclusive |
| lighter | mlp | mlp | mlp | inconclusive |
| skew | mlp | mlp | mlp | mlp |
| permute | mlp | mlp | mlp | mlp |
| shrink | mlp | mlp | mlp | mlp |
| copula | mlp | mlp | mlp | inconclusive |
| stuck | mlp | mlp | mlp | mlp |
