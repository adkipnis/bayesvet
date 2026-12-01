---
status: accepted
date: 2026-12-01
---

# 0001 - Draws scored against a reference, a truth or data

Three packages compared draws in code of their own: TabDGP's `fidelity`, MixedBench's posterior metrics and MetaBeta's `evaluation`.
BayesVet holds these comparisons once, for any method that returns draws (e.g. MCMC, variational or amortized inference).
It takes arrays and returns numbers, and it knows no model, likelihood, prior or pass mark.

## Decisions

1. Three tracks, each named by what the draws are scored against:
   - **Agreement:** a method's draws against a reference posterior's draws.
   - **Correctness:** posteriors against the true parameters over many simulated datasets, by their calibration (SBC ranks with simultaneous bands, coverage error) and their accuracy (NRMSE).
   - **Prediction:** predictive draws or the pointwise log-likelihood against observed data (e.g. the predictive NLL, the PSIS-LOO NLL).
2. What BayesVet leaves to its caller:
   - **Model statistics:** a posterior predictive check takes a statistic's draws and its observed value, and the caller computes the statistic (e.g. a GLMM's ICC).
   - **Densities:** the NLL of a true parameter, which needs the estimator's density and not its draws.
   - **Sampler diagnostics:** R-hat, ESS and the k̂ of importance weights, which are ArviZ's.
   - **Point estimates:** a decision track that scores a point estimate and its interval, until MixedBench scores one.
3. BayesVet is its own repository and imports none of the packages that use it.
4. Arrays and dependencies:
   - **Arrays:** NumPy floats with the draws on axis -2, (s, p) for one posterior and (b, s, p) for b datasets.
   - **Missing values:** NaN.
   - **Randomness:** the caller's generator, in every function that draws.
   - **Dependencies:** numpy, scipy, scikit-learn and arviz-stats, on Python 3.12 or newer, without torch.
5. Agreement's metrics are those of MixedBench's ADR 0005, amended 2026-11-19, moved here with their content unchanged. Per parameter:
   - **W1:** the Wasserstein-1 distance to the reference, in reference SDs.
   - **Mean difference:** the method's posterior mean minus the reference's, in reference SDs.
   - **SD ratio:** the method's posterior SD over the reference's.
   - **Rank statistic:** each reference draw's rank within the method's draws, and twice the area between the ranks' distribution function and the diagonal, so that 0 is the same shape and 1 is disjoint.

   And one over the parameters jointly:
   - **C2ST:** scikit-learn's random forest with its defaults, each column ranked over both samples, five stratified folds and the balanced accuracy, seeded by the caller's generator. It follows TabDGP's `c2st`, which follows [sbi's](https://github.com/sbi-dev/sbi/blob/v0.27.0/sbi/utils/metrics.py).
6. Two nulls, since the floor a score is read against depends on how the draws were made:
   - **Chain-split null:** two of a reference's four chains scored against the other two, averaged over the three splits, with the half that holds chain 0 playing the method. The null of the mean difference is its mean absolute size, and the SD ratio's is its mean absolute logarithm, reported as a ratio of at least 1.
   - **Permutation null:** any two-sample statistic rerun on shuffled sample labels, with the p-value (k + 1)/(B + 1) for k of B permuted statistics at or above it ([Phipson and Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).
7. An experiment in `experiments/` settles the classifier and the rank statistic's form, by the rules MixedBench's ADR 0005 fixed before it runs:
   - **Data:** the reference draws of every problem of MixedBench's suite 1.1, read as files.
   - **Perturbations:** a shifted mean, an inflated and a deflated scale, a marginal replaced by a Gaussian of its mean and SD, and the correlations broken by permuting each column.
   - **Grid:** a shift of 0.05, 0.1, 0.2 and 0.5 reference SDs, a scale multiplied and divided by 1.1, 1.25, 1.5 and 2, and the Gaussian marginal and the permuted columns in a quarter, a half and all of the perturbed draws.
   - **Detection:** each split in turn has its half with chain 0 perturbed and scored against the other half, and a perturbation is detected when the average of the three scores exceeds the largest of the problem's three null scores. Under a metric per parameter, a problem counts by the share of its global parameters on which the perturbation is detected.
   - **Margin:** a challenger replaces a default if it leads by 10 points at some size of a perturbation and trails by 10 points at none.
   - **Classifier:** the forest, unless sbibm's MLP detects the broken correlations on at least 10 points more of the problems.
   - **Form:** the area form, unless the five-quantile form (the 10, 25, 50, 75 and 90% quantiles of the ranks against uniform) detects some perturbation on at least 10 points more of the problems.
   - **Rank statistic:** dropped if it detects no perturbation on at least 10 points more of the problems than W1 and its curves read no more clearly.
   - **Challengers:** in `experiments/`, never in the package.
8. Versions:
   - **0.x:** until the experiment settles the forms.
   - **Major:** any change to the numbers a released function returns.
   - **Minor:** a new function.

## Considered options

| question | chosen | rejected |
|---|---|---|
| home | its own repository | a MixedBench module |
| reuse | agreement and correctness built here | sbi, BayesFlow or ArviZ as the source |
| arrays | NumPy | torch |
| a consumer's pin | a range of majors | an exact version |
| null for MCMC draws | the chain split | permutations |
| model statistics | the caller's | in BayesVet |

1. **Home:** a MixedBench module would pull MixedBench's data readers (pyreadr, rdata, pyreadstat) into MetaBeta and TabDGP.
2. **Reuse** (checked on 2026-12-01 against sbi 0.27.0, BayesFlow 2.1.1, sbibm 1.1.0 and arviz-stats 1.3.3):
   - **C2ST:** none computes this form, since sbi z-scores the columns and scores the plain accuracy on unstratified folds, and BayesFlow trains an MLP.
   - **Per parameter:** none computes W1 in reference SDs, the signed comparisons or the rank statistic.
   - **sbi and BayesFlow:** sbi needs torch, and BayesFlow needs Keras and a Python below 3.14.
   - **ArviZ:** no two-sample checks and no SBC ranks, and its simultaneous bands are being removed.
   - **Adopted:** scipy's `wasserstein_distance`, and arviz-stats' array interface (`psislw`, `pareto_khat`, `loo`) for prediction's PSIS.
3. **Arrays:** torch would reach every user of MixedBench and TabDGP, and the comparisons run on a CPU.
4. **A consumer's pin:** MetaBeta installs both BayesVet and MixedBench, so an exact pin in MixedBench would clash with the newer BayesVet that MetaBeta needs. A test in MixedBench that scores fixed draws against stored numbers catches a change instead, one from scikit-learn's forest included.
5. **Null for MCMC draws:** a permutation null treats the draws as exchangeable, which autocorrelated draws are not, so its floor is too low. It is exact for independent draws such as TabDGP's summary vectors.
6. **Model statistics:** a GLMM's within-group SD or a Poisson deviance belongs to the package that knows the model, and BayesVet compares a statistic's draws with its observed value.

## Consequences

- **TabDGP:** imports `c2st` and the permutation null, and keeps `distances`, `containment`, `recall` and `precision`, which check a generator and not a posterior.
- **MixedBench:** keeps its scorer, the parameter classes and the frozen nulls, and computes the nulls with BayesVet.
- **MetaBeta:** its 0.9.0 `evaluation` is read for ideas, and correctness and prediction are written from scratch, with normalized weights, ties counted half and seeded bands.
