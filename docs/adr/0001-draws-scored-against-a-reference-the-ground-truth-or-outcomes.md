---
status: accepted
date: 2026-12-01
---

# 0001 - Draws are scored against a reference, the ground truth or outcomes

BayesVet scores the draws of a Bayesian method (e.g. MCMC, variational or amortized inference).
Its three panels score the draws against a reference, the ground truth or observed outcomes.
It knows no model, likelihood, prior or pass mark.

On 2026-12-14, a [retune on two folds grouped by table](https://github.com/adkipnis/bayesvet/issues/22) replaced the first tuning of the classifier two-sample test (C2ST). It kept every decision, and the reasons for the classifiers now rest on it.

## Decisions

1. BayesVet has three panels, each named by what it scores the draws against:
   - agreement scores a method's draws against a reference's draws.
   - correctness scores the calibration and recovery of posteriors against the ground truth over many simulated datasets.
   - prediction scores predictive draws or a pointwise log-likelihood against observed outcomes.
2. BayesVet leaves to its caller what needs the model or the sampler:
   - the caller computes a model's statistics (e.g. the intraclass correlation of a mixed model).
   - a posterior predictive check takes a statistic's draws and its observed value.
   - the caller computes the negative log-likelihood of the ground truth, since it needs the method's density and not its draws.
   - ArviZ computes the sampler diagnostics: R-hat, the effective sample size and the k̂ of importance weights.
   - a decision panel (which would score a point estimate and its interval) waits until a user needs one.
3. BayesVet is its own repository and imports none of the packages that use it.
4. BayesVet depends on numpy, scipy, scikit-learn and arviz-stats, on Python 3.12 or newer.
5. Arrays are NumPy floats with the draws on axis -2:
   - one posterior is (s, p), for s draws of p parameters, and b datasets are (b, s, p).
   - a missing value is NaN.
   - every function that draws takes the caller's generator.
6. Agreement computes four metrics per parameter:
   - the Wasserstein-1 distance (W1) to the reference, in reference standard deviations (SDs).
   - the PIT distance: the area between the diagonal and the distribution function of the probability integral transforms (PITs), which rank each reference draw among the candidate's draws (a tie counted half).
   - the bias: the candidate's posterior mean minus the reference's, in reference SDs.
   - the sigma ratio: the candidate's posterior SD over the reference's.
7. C2ST scores the parameters jointly:
   - it ranks each column over both samples, and a missing draw ties below every observed one.
   - the statistic is the AUC, averaged over five stratified folds.
   - `classifier='forest'` (the default) is scikit-learn's random forest with leaves of at least 5 draws.
   - `classifier='mlp'` is scikit-learn's multilayer perceptron at a learning rate of 3e-3.
   - the perceptron weighs each draw by the inverse of the size of its sample. This way, the candidate and the reference count alike.
8. Two nulls give a score its floor:
   - the chain-split null serves MCMC draws, and the permutation null serves independent draws.
   - the chain-split null takes the half that holds chain 0 as the candidate.
   - the chain-split null of the bias is its mean absolute size.
   - the chain-split null of the sigma ratio is its mean absolute logarithm (reported as a ratio of at least 1).
   - the permutation null's p-value is (k + 1)/(N + 1) for k of N permuted statistics at or above the observed one (see [Phipson and Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).
9. Two experiments chose agreement's forms:
   - the [forms experiment](../../experiments/forms/forms.ipynb) found W1 equally or more sensitive on all posterior perturbations and kept both classifiers of C2ST.
   - the [tuning](../../experiments/tuning/README.md) chose each classifier's settings on two folds grouped by table, and tested each fold's picks on the other fold.
   - agreement's modules name the metric and the classifier they recommend for each difference.
   - their code lives in `experiments/`, never in the package.
10. From 0.1.0 on, a change to the numbers a released function returns is a minor release, and a new function is a patch.

## Considered options

| question | chosen | rejected |
|---|---|---|
| home | its own repository | a module of one of its users |
| reuse | agreement and correctness built here | sbi, BayesFlow or ArviZ as the source |
| model statistics | computed by the caller | computed in BayesVet |
| arrays | NumPy | PyTorch |
| moments | the mean and the SD | higher moments, correlations |
| metrics per parameter | W1, the PIT distance, the bias, the sigma ratio | rank-MAD |
| the PIT distance | the area | twice the area |
| joint metric | C2ST | maximum mean discrepancy (MMD) |
| C2ST's statistic | the AUC | the balanced accuracy |
| C2ST's classifier | an argument of two | one classifier, a switch by p |
| the perceptron | scikit-learn's default at a learning rate of 3e-3 | sbibm's and BayesFlow's networks |
| the forest | scikit-learn's default with leaves of 5 | scikit-learn's default, 500 trees, every parameter per split |
| a missing draw in C2ST | tied below the observed draws | -1 below the ranks |
| the perceptron's samples | weighed alike | unweighted |
| null for MCMC draws | the chain split | permutations |
| a user's pin | a range of patches | an exact version |

1. **Home:**
   - A module of one user would pull that user's dependencies (e.g. its data readers) into every other user.
2. **Reuse** (checked on 2026-12-01 against sbi 0.27.0, BayesFlow 2.1.1, sbibm 1.1.0 and arviz-stats 1.3.3):
   - No library computes agreement's metrics in these forms (e.g. sbi's C2ST z-scores the columns and scores the plain accuracy on unstratified folds).
   - sbi needs PyTorch, and BayesFlow needs Keras and a Python below 3.14.
   - ArviZ has no two-sample checks and no simulation-based calibration ranks, and it is removing its simultaneous bands.
   - BayesVet adopts scipy's `wasserstein_distance` and arviz-stats' array interface (`psislw`, `pareto_khat`, `loo`) for Pareto-smoothed importance sampling.
3. **Arrays:**
   - PyTorch would reach every user.
   - The comparisons run on a CPU.
4. **Moments:**
   - C2ST detects broken correlations, and W1 detects a changed shape.
   - Skewness and kurtosis are noisy on autocorrelated draws.
5. **Metrics per parameter:**
   - The PIT distance is 0 only for equal distributions. It stops at 1/2 once the samples are disjoint, but W1 keeps growing (see the [`pit-distance`](../../experiments/pit-distance/pit-distance.ipynb) notebook).
   - In the limit, the PIT distance averages the gap between both distribution functions over the draws of both samples, while W1 integrates the same gap along the parameter.
   - Rank-MAD, MetaBeta's original metric of a posterior's shape against NUTS, ranks the reference's draws among the candidate's in the same way. It then averages the gap between five quantiles of the PITs (0.10 to 0.90) and their levels, while the PIT distance implicitly averages that gap over all levels.
   - In the forms experiment, the PIT distance is better than W1 on no change. Thus, agreement's docstring names W1 for every change the PIT distance detects.
   - Unlike W1, the PIT distance is invariant to monotone transforms of a parameter (e.g. σ, log σ and σ²), and its floor is the same for every shape of the posterior. It is also invariant to the direction of changes to the posterior spread (a halving and a doubling of posterior spread get the same PIT distance).
   - The sigma ratio is better than both on a changed spread.
6. **Joint metric:**
   - MMD computes its bandwidth from the pooled draws. Thus, the method under test moves its own yardstick.
   - MMD's value has no unit a reader knows.
7. **C2ST's statistic:**
   - A weak classifier lowers the AUC less than the accuracy (see [Bansal, Chen and Scott 2026](https://arxiv.org/abs/2507.17026)).
8. **C2ST's classifier:**
   - In the forms experiment, the perceptron wins the joint changes in every bin of p, and the forest wins the shape of a marginal in the suite.
   - A fixed switch by p would lose some of these wins.
   - The forest wins five changes in the suite, and the perceptron wins three. Thus, the forest is the default.
9. **The perceptron:**
   - In the tuning, scikit-learn's default network at a learning rate of 3e-3 scored best on one fold. On the other fold, it was the fastest of the networks that tied with the best.
   - sbibm's network scored best there, but it ran slower.
   - No network with BayesFlow's training schedule tied.
10. **The forest:**
    - In the tuning, the forest with leaves of at least 5 draws scored best on both folds and ran fastest.
11. **A missing draw in C2ST:**
    - The value -1 left a gap below the ranks, which moved the forest's probabilities on held-out draws.
    - The AUC then read -1 differently from a tie below every observed draw.
12. **The perceptron's samples:**
    - The weights make the perceptron's training loss count both samples alike.
    - At equal sizes (as in both experiments), every weight is 1.
    - The forest stays unweighted.
    - With 1,000 candidate draws and 600 reference draws shifted by 0.5 SD, the forest's AUC was 0.588 without the weights and 0.587 with them (averaged over 10 seeds).
13. **Null for MCMC draws:**
    - A permutation null treats the draws as exchangeable, but autocorrelated draws are not.
    - Its floor on MCMC draws is too low.
    - The permutation null is exact for independent draws.
14. **A user's pin:**
    - A package that installs two users of BayesVet would clash if one pinned an exact version.
    - A test in a user that scores fixed draws against stored numbers catches a change instead.

## Amendment 2026-12-10: weights on the natural scale

- **Decision:** a function that reads weights takes them on the natural scale, one per draw as
  (b, s), and divides them by their sum per posterior. A weight of 0 drops its draw, and a
  negative or non-finite weight raises.
- **Why not log weights (as ArviZ takes them):** MetaBeta's importance sampling returns its weights
  normalized on the natural scale, and a weight that underflowed is exactly 0. A caller would
  have to take their log, which warns on every 0.

## Amendment 2026-12-13: W1 without scipy

- **Decision:** W1 sorts each sample once over a chunk of parameters and sums the area between
  their quantile functions. It replaces scipy's `wasserstein_distance`, which BayesVet adopted
  under reuse (option 2), and a test matches it to scipy per parameter at equal and unequal
  sizes and with ties.
- **Why:** scipy sorts both samples and their pool anew in one call per parameter, and the
  permutation null calls W1 200 times. On one posterior of 2 to 198 parameters at 1,000 and
  4,000 draws, our W1 ran 2.13 to 6.66 times faster, with its memory within the chunk floor
  ([the efficiency study](../../experiments/efficiency/efficiency.ipynb)).

## Amendment 2026-12-15: no ensemble of C2ST's classifiers

- **Decision:** C2ST keeps its two classifiers, and an ensemble of both does not join them. A
  [run on suite 1.1](../../experiments/ensemble/README.md) tested the ensemble against each
  classifier by rules fixed before its first result, and the ensemble was dropped. The ensemble
  averaged the probabilities of both classifiers, not their labels (a hard vote), since the AUC of
  labels is the balanced accuracy, which this ADR rejected as C2ST's statistic (option 7).
- **Why:** The ensemble was not at least as good as the better classifier on every change in the
  suite, since the forest beat it on three.

## Amendment 2026-12-15: agreement takes the candidate's weights and batches over datasets

Agreement scores b datasets in one call, as correctness and prediction do. It scores an
importance-sampled candidate by its weights, without resampling it.

- **Datasets:** every metric takes the candidate as (b, s, p) and the reference as (b, s', p). C2ST
  returns (b,), and the metrics per parameter return (b, p).
- **Weights:** only the candidate takes weights, as (b, s). The reference is always unweighted.
- **Moments:** the bias and the sigma ratio use the candidate's weighted mean and SD.
- **W1:** without weights, W1 is still the area between the quantile functions, and its numbers do
  not change. With weights, it sums the area between the distribution functions over the pooled
  sorted draws. Equal weights match the unweighted W1 up to roundoff.
- **PIT distance:** a weighted candidate ranks each reference draw by the weight of its draws
  below it.
- **C2ST:** each candidate draw counts by its weight in the classifier's fit and in each fold's
  AUC. Equal weights reach the classifiers as no weights, which reproduces the unweighted C2ST
  bitwise.
- **Absent parameters:** a parameter scores NaN in a dataset where its reference is NaN in every
  draw. C2ST leaves its column out of that dataset's classifier.
- **Missing draws:** C2ST refuses a non-finite draw of a present parameter, as the metrics per
  parameter do. Thus, no draw ties below the others any more (decision 7).
- **Random-split null:** a third null serves a reference of independent draws (e.g. from
  variational inference). It scores a random half of the reference against the other half,
  averaged over three splits.
- **Permutation null:** the permutation null takes no weights. Thus, a weighted candidate takes the
  chain-split or the random-split null. Like the split nulls, it folds the signed metrics. This
  way, a departure in either direction lowers the p-value.
- **Absence in the nulls:** the permutation null finds the absent parameters once, in the
  reference. A p-value is NaN where its statistic and its whole null are NaN together. Any other
  NaN raises.
- **Why:**
  - Resampling a weighted candidate adds noise to its scores. In C2ST, it would also put copies of
    the heavy draws into both the training and the held-out folds, which likely lifts the AUC of
    even an exact candidate.
  - Weights give the candidate's quantile function its own steps in each dataset and parameter.
    Thus, W1 cannot share one grid of levels across them. The pooled draws need no grid, and they
    ran 2.8 to 3.5 times faster than scipy on 512 datasets of 2 to 198 parameters (see
    [the efficiency study](../../experiments/efficiency/efficiency.ipynb)).
  - On unweighted draws from 7 parameters on, the pooled draws took 1.2 to 2.7 times as long as the
    quantile functions.
  - No posterior C2ST of sbi, BayesFlow or sbibm takes weights, but conditional two-sample tests
    [weight a classifier's fit and its accuracy alike](https://arxiv.org/abs/2410.16636).
  - scikit-learn's forest draws another bootstrap once it gets weights, even weights of all ones.
  - A tied absent parameter would be a constant column, which still changes the forest's features
    per split and the perceptron's initial weights.
  - Permutations treat the pooled draws as exchangeable, but a weighted candidate's draws come from
    its proposal.
  - The split nulls read only the reference, which lets a caller freeze them per problem.
  - With only the upper tail counted, a candidate shifted down by one reference SD had a p-value of
    1.0.

## Amendment 2026-12-20: plots of the panels' outputs

- **Decision:**
  - `bayesvet.plotting` needs matplotlib, which the extra `bayesvet[plotting]` installs. Nothing
    else in `bayesvet` imports it, so `import bayesvet` runs without matplotlib, and decision 4
    still lists every required dependency.
  - Each plot takes one matplotlib `Axes`. Its variant `_from_scores` (e.g.
    `recovery_from_scores`) visualizes the arrays it is given and computes no score of its own. The
    posterior PIT plot's variant plots the `Bands` that `simultaneous_bands` returns.
  - The plot itself (e.g. `recovery`) scores one method's draws, weighted or not, with the panel
    and visualizes the scores through its variant. Its box averages the scores over the parameters
    and leaves an absent one out. `plotting.w1_distance` plots an unweighted candidate beside its
    permutation null and a weighted one beside the random-split null of the reference.
  - `bayesvet.summaries` is public. It returns each posterior's mean, SD and central credible
    interval, weighted or not.
  - The ECDF of the predictive PITs gets no band, since the PITs of one dataset share one
    posterior and are dependent.
  - `plotting.marginal` plots one parameter's marginals in one dataset as the ECDFs of the
    candidate's and the reference's draws, in reference SDs from the reference's mean, and shades
    the area between them, which is the W1 that agreement returns. It has no variant `_from_scores`,
    since it visualizes the draws themselves.
- **Why:**
  - arviz-plots 1.3.2 takes no precomputed bands, and its main removes its own. A (b, p) array
    also enters it only as an xarray `Dataset` with named dims.
  - A plot that recomputes from the draws cannot visualize a saved summary, whose draws are gone.
  - A caller who scores the draws by hand writes the same steps again for every figure.
  - A prefix `plot_` would tell the two functions apart by nothing, since both plot. The suffix
    names what the variant takes, and the bare name goes to the plot that takes the draws.
  - The permutation null takes no weights, since a weighted candidate's draws are not
    exchangeable with the reference's.
  - A recovery scatter needs the posterior means, which only a private helper returned.
  - arviz-plots 1.3.2 deprecates its band on the PIT for the same reason.
  - A density of the marginals needs a kernel density estimate, but the `kde` of arviz-stats 1.3.3
    takes no weights, scipy's `gaussian_kde` corrects no boundary, and either needs a bandwidth.
    The derivative of an ECDF needs a bandwidth too, since it is a spike at each draw until it is
    smoothed. The ECDFs need none, and the area between them is W1, while the area between two
    densities is twice their total variation distance.

## Amendment 2026-12-28: density plots and a contraction without ground truth

- **Decision:**
  - `plotting.posterior_density` plots the posterior density of each parameter for a single dataset.
    If `prior` draws are provided, the prior's density is plotted behind it, and the score box shows
    the contraction.
  - `plotting.predictive_density` plots the density of a single dataset's outcomes over the
    densities of its replications (their median and central interval). If all outcomes and
    replications are whole numbers (e.g. counts), we instead plot the outcomes' share of each value
    as a line across violins of the replications' shares.
  - For the densities and the violins, we use scipy's weighted kernel density estimate (KDE). We
    reflect the kernels at each end of the range across the sample or the plot, whichever lies
    further out. `marginal` keeps its ECDFs.
  - Neither density plot has a `_from_scores` variant (both visualize the draws themselves).
  - `posterior_density` takes one `Axes` per parameter. `marginal` now does so too, instead of
    plotting a single parameter.
  - If `show_scores=False`, a plot leaves out its score box.
  - `summaries.measure_contraction` replaces `correctness.contraction`. It returns the (weighted)
    contraction of each posterior from its prior, and it takes an `absent` mask instead of the
    ground truth.
- **Why:**
  - With one `Axes` per parameter, a caller fills the row of a grid in one call.
  - `show_scores` is a convenience for figures that the score box would clutter.
  - The contraction compares a posterior with its prior and needs no ground truth. Thus, it also
    summarizes the posterior of a real dataset.
  - We plot a posterior and its prior as densities, as a narrow posterior then reads as a spike over
    a flat prior. In ECDFs, the same posterior only reads as a steep step.
  - We use scipy's KDE, as the KDE of arviz-stats 1.3.3 takes no weights.
  - Without the reflection, a sample piled at a bound (e.g. a scale near 0) would dip at that bound
    and have a tail beyond it. ArviZ also reflects its KDE.
  - A single dataset holds few outcomes, which span less than their support. If we reflected at the
    ends of their own range, their density would be 0 beyond it. Thus, we reflect at the ends of the
    plot if they lie further out.
  - A KDE would smooth discrete outcomes into a false density.

## Amendment 2026-12-29: pair plot, line ends, rootogram and the colors of marginals

- **Decision:**
  - In `plotting.posterior_density`, the posterior's line runs 3 bandwidths past the outermost
    draws, but stops at the prior's outermost draw if that comes first. Without a `prior`, the line
    stops at the outermost draws.
  - `plotting.posterior_pairs` plots each pair of parameters of the posterior for a single dataset.
    The diagonal shows the `posterior_density` of each parameter. The cells below the diagonal show
    the regions that hold 50% and 95% of the density of each pair, and the cells above it show the
    draws. The draws stay vectors in a PDF.
  - For the regions, we use scipy's weighted KDE of the pair. We reflect the kernels at the ends of
    both parameters' lines.
  - Each parameter spans its posterior's line, widened to the ground truth.
  - The densities on the diagonal are plotted on a twin `Axes`, which has a y-axis of its own.
  - `plotting.pair_grid` lays out the grid of the pair plot. It takes the draws and returns one row
    and one column per present parameter.
  - `posterior_pairs` has no `_from_scores` variant (it visualizes the draws themselves).
  - `plotting.predictive_density` plots counts up to 30 as a rootogram instead of violins. Each
    count shows the outcomes' proportion as a black line over the central intervals of the
    replications' proportions at the `level` (light) and at 50% (dark). A count that neither the
    outcomes nor the replications take gets no line. The intervals of neighboring counts are
    connected as steps. The proportions are on a square-root scale. A proportion outside the
    posterior's interval at the `level` is marked red.
  - The prior's interval at the `level` lies behind the posterior's. Its 50% interval is left out.
  - Larger counts are plotted as densities, all with the bandwidth of the outcomes. If all outcomes
    are equal, they are plotted as a rootogram instead.
  - Outcomes of 0 and 1 keep their violins, also if a replication holds a larger count.
  - The outcomes alone decide between the three plots of counts.
  - `plotting.marginal` takes the `color` of the candidate (dark green by default). The reference is
    gray. The area between their ECDFs is shaded in a light, grayish version of the candidate's
    color.
- **Why:**
  - A line that stops at the outermost draws looks cut off where the posterior thins out.
  - The prior's draws show the support. Thus, the line of a correlation never runs past 1. Without
    a prior, nothing shows the support, and the line claims no density beyond the draws.
  - The densities of single parameters don't show how the parameters depend on each other.
  - For each rasterized cell, matplotlib holds an image of the whole figure until a PDF is written.
    The PDF of 6 parameters thus took 3.4 GB of memory, against 0.3 GB with vectors.
  - The regions show the shape of the dependence. The points show outliers and clusters that the
    KDE smooths over.
  - A parameter piled at a bound has a line that stays high there. With the same reflection, the
    regions reach the bound too.
  - A wide prior would shrink the regions and points to dots if each parameter spanned its prior.
  - The y-axis of a cell belongs to the parameter of its row, but a density needs its own scale.
  - An absent parameter would leave an empty row and column in a grid of all parameters.
  - One violin per count becomes too thin to read once there are many counts.
  - Säilynoja et al. (2025, https://arxiv.org/abs/2503.01509) recommend the rootogram for few
    distinct counts and a KDE for many.
  - The square-root scale keeps rare counts visible.
  - Connected intervals show the shape of the distribution at a glance. bayesplot's rootogram
    connects them too.
  - The intervals have the shades of the regions in the pair plot. Thus, light reads as 95% and dark
    as 50% in both plots.
  - The prior's 50% interval would blend with the posterior's intervals into a third shade.
  - The lines of more than 30 counts run together in a cell of `comparison`.
  - The outcomes are the same for every method. Thus, each method in a column gets the same plot.
  - Under a vague prior, some replications hold nearly equal counts. With a bandwidth of its own,
    such a replication spikes and flattens the other curves.
  - Equal outcomes have no spread to set a bandwidth.
  - Crimson marks an observed value outside its interval in the plots of prediction. Thus, the
    crimson shade of `marginal` read as a warning, also for a candidate in agreement.
  - With a color of its own, a caller can tell the marginals of several methods apart.

## Amendment 2026-12-29: the maximum and the power of the PIT distance

- **Correction:** the PIT distance reaches 1/2 only if one sample lies entirely above the other.
  Disjoint samples can score less (e.g. 1/4 if half of the candidate's draws lie below the reference
  and half above it).
- **Decision:** W1 stays the default for the shape of a marginal. Agreement's docstring now names
  the PIT distance for a shift of a marginal with a long tail (e.g. a poorly identified variance) or
  with separated modes.
- **Why:**
  - In the simulations of the
    [`pit-distance`](../../experiments/pit-distance/pit-distance.ipynb) notebook, the PIT distance
    detects such a shift more often than W1. A few extreme draws or the empty stretch between two
    modes make W1 noisy, but they hold little of the probability.
  - W1 detects a wrong spread, a missing tail or wrong weights of the modes more often, unless a
    very long tail is too narrow or cut off.
  - No SD in MixedBench's suite 1.1 has a tail that is long enough for the PIT distance to win, but
    some variances do. Thus, the verdict of the forms experiment only covers posteriors with tails
    like these.
