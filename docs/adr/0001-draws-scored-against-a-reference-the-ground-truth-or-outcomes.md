---
status: accepted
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
6. Agreement computes three metrics per parameter, as [MixedBench's ADR 0005](https://github.com/adkipnis/mixedbench/blob/main/docs/adr/0005-metrics-tracks-opponents.md) (amended 2026-11-19) defines them:
   - the Wasserstein-1 distance (W1) to the reference, in reference standard deviations (SDs).
   - the mean difference: the candidate's posterior mean minus the reference's, in reference SDs.
   - the sigma ratio: the candidate's posterior SD over the reference's.
7. The classifier two-sample test (C2ST) scores the parameters jointly, as TabDGP's `c2st` does (see [sbi's `c2st`](https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py)):
   - each column is ranked over both samples, and a missing draw ties below every observed one.
   - the statistic is the area under the receiver operating characteristic curve (AUC), averaged over five stratified folds.
   - a `classifier` argument chooses scikit-learn's random forest with its default settings but leaves of at least 5 draws (`forest`, the default) or scikit-learn's multilayer perceptron with its default settings at a learning rate of 3e-3 (`mlp`).
   - the perceptron weighs each draw by the inverse of its sample's size, so the candidate and the reference count alike.
8. Two nulls give a score its floor:
   - the chain-split null serves MCMC draws, and the permutation null serves independent draws.
   - the chain-split null scores two of a reference's four chains against the other two and averages over the three splits. The half that holds chain 0 plays the candidate.
   - the chain-split null of the mean difference is its mean absolute size. The sigma ratio's is its mean absolute logarithm, reported as a ratio of at least 1.
   - the permutation null reruns any metric on shuffled sample labels. Its p-value is (k + 1)/(B + 1) for k of B permuted statistics at or above the observed one (see [Phipson and Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).
9. An experiment over MixedBench's reference draws chose the metrics per parameter, C2ST's statistic and its classifiers (see [the forms experiment](#the-forms-experiment) below).
   A tuning on 80% of the same problems chose the perceptron and the forest before it (see [the tuning of the classifiers](#the-tuning-of-the-classifiers) below).
   Their challengers live in `experiments/`, never in the package.
   `agreement`'s module docstring names the metric and the C2ST to read for each difference.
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
| metrics per parameter | W1, the mean difference, the sigma ratio | the PIT distance |
| C2ST's statistic | the AUC | the balanced accuracy |
| C2ST's classifier | an argument of two | one classifier, a switch by p |
| the perceptron | scikit-learn's default at a learning rate of 3e-3 | sbibm's and BayesFlow's networks |
| the forest | scikit-learn's default with leaves of 5 | scikit-learn's default, 500 trees, every parameter per split |
| a missing draw in C2ST | tied below the observed draws | -1 below the ranks |
| the perceptron's samples | weighed alike | unweighted |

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
   - C2ST detects broken correlations, and W1 detects a changed shape.
   - Skewness and kurtosis are noisy on autocorrelated draws.
7. **Null for MCMC draws:**
   - A permutation null treats the draws as exchangeable, but autocorrelated draws are not, so its floor is too low.
   - The permutation null is exact for independent draws (e.g. TabDGP's summary vectors).
8. **A consumer's pin:**
   - MetaBeta installs both BayesVet and MixedBench, so an exact pin in MixedBench would clash with the newer BayesVet that MetaBeta needs.
   - A test in MixedBench that scores fixed draws against stored numbers catches a change instead, including one from scikit-learn's forest.
9. **Metrics per parameter:**
   - The PIT distance ranks each reference draw among the candidate's draws, which is its probability integral transform (PIT), and doubles the area between the ranks' distribution function and the diagonal.
   - It is 0 only for equal distributions, and it stops at 1 once the samples are disjoint, where W1 keeps growing (see the [`pit-distance`](../../experiments/pit-distance/pit-distance.ipynb) notebook).
   - In the forms experiment, the PIT distance is better than W1 on no change, in the suite or in any subgroup.
   - W1 is better than the PIT distance on an inflated or deflated spread, a flatter bulk, lighter tails and skew in the suite, and on heavier tails for p 16-198.
   - The sigma ratio is better than both on an inflated and on a deflated spread, in the suite and in every subgroup.
   - The mean difference is equivalent to both on a shift and better than neither on any change.
10. **C2ST's statistic:**
    - A weak classifier lowers the AUC less than the accuracy (see [Bansal, Chen and Scott 2026](https://arxiv.org/abs/2507.17026)).
    - Like the balanced accuracy, the AUC is 0.5 for a classifier that cannot tell the samples apart, at any sizes.
11. **C2ST's classifier:**
    - Each of the two classifiers is best on some change in the forms experiment.
    - The perceptron wins the joint changes in every bin of p, and the forest wins the shape of a marginal in the suite, so a fixed switch by p would lose some of their wins.
    - The forest costs least in the suite and in every bin of p, so it is the default.
12. **The perceptron:**
    - The tuning compared 16 networks from four published setups and four variants of its first pick (see [the tuning of the classifiers](#the-tuning-of-the-classifiers) below).
    - scikit-learn's default network at a learning rate of 3e-3 tied with the best network, and it was the fastest of the ties.
    - sbibm's network, which `mlp` was before, tied too, at 45.64 CPU seconds per C2ST against the pick's 8.24.
    - BayesFlow's training schedule, which `mlp_early` followed, tied with no width or depth.
    - On the held-out problems, the pick was better than the forest on some joint changes, so the fallback to sbibm's network did not apply.
13. **The forest:**
    - A pilot tuned the forest as the tuning tuned the perceptron (see [the tuning of the classifiers](#the-tuning-of-the-classifiers) below).
    - Leaves of at least 5 draws tied with the best forest, and they were the fastest of the ties.
    - The pilot's rule, fixed before its run, kept the default forest if it tied with the best, which it did. After reading the result, the pick followed the perceptron's rule instead, so that both classifiers are tuned alike.
14. **A missing draw in C2ST:**
    - The tie gives the same ranks as a fill below every value.
    - The value -1 left a gap below the ranks, which moved the forest's probabilities on held-out draws, so the AUC read it differently from a fill below every value.
15. **The perceptron's samples:**
    - BayesFlow's network, which `mlp_early` was, stopped once its accuracy on held-out draws stalled, and at unequal sizes a guess of the larger sample already reaches that accuracy.
    - At 1,000 candidate and 600 reference draws, with the reference shifted by 0.5 SD, its AUC was 0.463 without the weights and 0.617 with them.
    - The tuned perceptron stops on its training loss, and it keeps the weights so that its loss weighs both samples alike.
    - At equal sizes, as in both experiments, every weight is 1, and the perceptron's numbers do not change.
    - The forest stays unweighted, since at the same sizes and shift its AUC was 0.588 without the weights and 0.587 with them, averaged over 10 seeds.

## Consequences

- **TabDGP:** imports `c2st` and the permutation null.
  - Its statistic changes from the balanced accuracy of its own `fidelity.c2st` to the AUC, and its permutation p-values keep their meaning.
  - It keeps `distances`, `containment`, `recall` and `precision`, which check a generator and not a posterior.
- **MixedBench:** keeps its scorer, the parameter classes and the frozen nulls.
  - It computes the nulls with BayesVet.
  - It scores three numbers per parameter and C2ST's AUC.
- **MetaBeta:** reads metabeta 0.9.0's `evaluation` for ideas only.
  - Correctness and prediction are written from scratch.

## The forms experiment

The experiment in [`experiments/forms`](../../experiments/forms/forms.ipynb) scored the 1,000 problems of MixedBench's suite 1.1.
On each problem, two of the reference's four chains played the candidate and the other two the reference, in each of the three ways to split them.
Twelve changes, each at six doubling sizes, changed the candidate half in a known way: a shift, an inflated or deflated spread, a flatter or sharper bulk, heavier or lighter tails, skew, permuted rows, shrunk correlations, a Gaussian copula and a stuck chain.
A method detected a change on a problem when its score, averaged over the three splits, exceeded the largest of its three null scores.
A first version (c457ddf) held each challenger to a harsher bar than its default, so the second holds both methods of a pair to one rule.
The third version replaced the networks of sbibm and BayesFlow by the tuned perceptron, and it ran each task on one CPU instead of four.
The fourth version replaced scikit-learn's default forest by the tuned one, with leaves of at least 5 draws.
One method of a pair is better when the lower end of the 95% bootstrap interval of their difference in detection rate reaches a margin of 5 points.
The two are equivalent when the interval lies within 5 points of zero.
A method stays if it is better than every rival on at least one change, in the whole suite or in a bin of the number of parameters p (2-5, 6-15, 16-198).
A classifier's win counts only where its median CPU time lies within 10 times the cheapest classifier's.

- **`forest`:** best on a flatter or sharper bulk, heavier or lighter tails and skew in the suite, on an inflated or deflated spread for p 16-198, and on a stuck chain for p 2-5.
- **`mlp`:** best on permuted rows, shrunk correlations and the copula in the suite, and on a shift for p 2-5.
- **Floors:** at the smallest sizes, where nothing visible changed, the two classifiers detect a change on 7.1% to 11.2% of the problems (on the copula at 1/32, 7.1% vs. 8.2%). Every cell behind a win has the winner at 16.5% or more.
- **Seen:** the tuning chose the perceptron on 799 of these problems and the forest on 210 of them, so their verdicts here read high. The held-out test below reads both classifiers on the other 201.
- **Threads:** on four threads, a network's CPU time mostly counted threads that spun between its small matrix products. Three nulls of sbibm's network on nlme/BodyWeight/1 took 832.3 CPU seconds in 209.5 wall seconds at four threads, and 152.9 in 153.9 at one. So the third version ran on one thread.

Both classifiers lie within the ceiling in the suite and in every bin of p, so all their wins count.

| median CPU seconds | `forest` | `mlp` |
|---|---|---|
| suite | 3.2 | 8.4 |
| p 2-5 | 3.0 | 6.0 |
| p 6-15 | 3.3 | 8.9 |
| p 16-198 | 5.3 | 10.2 |

### Verdicts

Each cell names the method that is better on the change in that subgroup, or reads equivalent or inconclusive.
The subgroups are the parameter classes for the metrics per parameter and the bins of p for every method.

**The PIT distance vs. W1**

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

**`forest` vs. `mlp`**

| change | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| shift | inconclusive | mlp | inconclusive | inconclusive |
| inflate | inconclusive | inconclusive | inconclusive | forest |
| deflate | inconclusive | inconclusive | inconclusive | forest |
| flatten | forest | forest | forest | forest |
| sharpen | forest | forest | forest | forest |
| heavier | forest | inconclusive | forest | forest |
| lighter | forest | forest | forest | forest |
| skew | forest | forest | forest | forest |
| permute | mlp | mlp | mlp | mlp |
| shrink | mlp | inconclusive | mlp | mlp |
| copula | mlp | mlp | mlp | mlp |
| stuck | inconclusive | forest | inconclusive | inconclusive |

## The tuning of the classifiers

The tuning in [`experiments/tuning`](../../experiments/tuning/tuning.py) chose the perceptron before the third version of the forms experiment ran.
It drew 799 of the 1,000 problems for the tuning and left 201 for a held-out test, in each bin of p alike.
The grid crossed two widths (100 units, or 10 per parameter), two depths (one or two layers) and the training schedules of sbibm, scikit-learn, sbi and BayesFlow into 16 networks.
Four variants of the first pick, scikit-learn's default network, changed its learning rate to 5e-4 or 3e-3 or its batch to 64 or 512.
Each network scored permuted rows, shrunk correlations and the copula against its own nulls, by the rule of the forms experiment.
Its score was its share of detections, averaged over the problems of each bin of p and then over the bins.
Its speed was its median CPU seconds per C2ST in each bin of p, averaged over the bins.
A network tied with the best while the 95% bootstrap interval of its deficit stayed within 5 points, and the fastest of the ties was picked.
Every network stayed within the bound of 180 CPU seconds per C2ST at the 90th percentile of each bin of p.

- **Pick:** scikit-learn's default network at a learning rate of 3e-3, with a score of 50.37 and a deficit of 0.17 to the best (interval -1.09 to 1.40), at a speed of 8.24 CPU seconds.
- **Best:** the same network with batches of 64, with a score of 50.54 at 16.26 CPU seconds.
- **sbibm's network:** a score of 48.92 at 45.64 CPU seconds.
- **BayesFlow's schedule:** a score of 39.35 at most.

A pilot then tuned the forest on 70 of the tuning's problems in each bin of p.
It scored scikit-learn's default forest and three changes of it alone, each a published default: 500 trees (ranger's), every parameter per split (bagging) and leaves of at least 5 draws (ranger's and randomForest's for regression).
The two changes that beat the default were then combined, and every forest was read by the perceptron's score, speed and ties.

- **Pick:** leaves of at least 5 draws, with a score of 41.96 and a deficit of 0.16 to the best (interval -1.08 to 1.43), at a speed of 3.88 CPU seconds.
- **Best:** 500 trees with leaves of 5, with a score of 42.12 at 19.21 CPU seconds.
- **Default:** a score of 39.79 and a deficit of 2.33 (interval 0.77 to 3.89), at 4.41 CPU seconds.
- **Rule:** fixed before the run, it kept the default if it tied with the best, which it did. After reading the result, the pick followed the perceptron's rule, so that both classifiers are tuned alike.

The held-out test read the perceptron's pick against the forest's pick on all twelve changes, by the rules of the forms experiment.
The perceptron was better on the copula in the suite and on permuted rows and shrunk correlations for p 6-15.
The forest was better on a flatter or sharper bulk, heavier or lighter tails and skew in the suite.
No cell read equivalent.
Against scikit-learn's default forest, which the test read first, the perceptron was also better on shrunk correlations in the suite.

**`mlp` vs. `forest` on the held-out problems**

| change | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| shift | inconclusive | inconclusive | inconclusive | forest |
| inflate | inconclusive | inconclusive | inconclusive | forest |
| deflate | inconclusive | inconclusive | inconclusive | forest |
| flatten | forest | forest | forest | forest |
| sharpen | forest | inconclusive | forest | forest |
| heavier | forest | inconclusive | forest | forest |
| lighter | forest | forest | forest | forest |
| skew | forest | forest | forest | forest |
| permute | inconclusive | inconclusive | mlp | inconclusive |
| shrink | inconclusive | inconclusive | mlp | inconclusive |
| copula | mlp | inconclusive | inconclusive | mlp |
| stuck | inconclusive | forest | inconclusive | inconclusive |

| median CPU seconds | `forest` | `mlp` |
|---|---|---|
| suite | 3.3 | 8.3 |
| p 2-5 | 2.9 | 5.8 |
| p 6-15 | 3.4 | 8.8 |
| p 16-198 | 5.3 | 10.2 |
