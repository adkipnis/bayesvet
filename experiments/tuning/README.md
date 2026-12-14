# The tuning of C2ST's classifiers

[`tuning.py`](tuning.py) compares the two classifiers of the classifier two-sample test (C2ST): the multilayer perceptron (MLP) and the random forest (RF).
It tunes them on 999 problems of MixedBench's suite 1.1 and tests them against each other, using 2-fold cross-validation.
Every choice below was [fixed before the first run](https://github.com/adkipnis/bayesvet/issues/22), and [`setup.json`](setup.json) records it.

## Design

- **Folds:** two halves of the problems, grouped by table (a problem's id without its last part) and stratified by bin of p.
- **Out of fold:** each fold picks an MLP and an RF on its own half, then the picks are tested on the other half.
- **MLPs:** we test the 16 grid configurations of the [first tuning](https://github.com/adkipnis/bayesvet/issues/19), and scikit-learn's default network at a learning rate of 5e-4 or 3e-3 or a batch of 64 or 512.
- **RFs:** we test scikit-learn's default, 500 trees, every parameter per split, leaves of 5, and 500 trees with leaves of 5.
- **Procedure:** to check sensitivity, we split the four chains of each problem into two halves and perturb one half in twelve known ways, each at six to eight sizes that double. Eight alter each marginal on its own (shift, inflate, deflate, flatten, sharpen, heavier and lighter tails, skew), three reorder the draws within each parameter and leave every marginal as it was (permute, shrink, copula), and one freezes a share of the draws at a single draw (stuck). A classifier detects a perturbation if its AUC, averaged over the three ways to split the chains, beats its largest AUC on the three unaltered splits (see the [forms experiment](../forms/forms.ipynb)).
- **Bound:** we exclude classifiers that take above 180 CPU seconds per C2ST at the 90th percentile of a bin of p.
- **Score:** a candidate's detections are averaged over the sizes of each perturbation, then over the perturbations, the problems of each bin of p and the bins.
- **Ties:** a candidate ties with the best of its kind if the 95% paired bootstrap interval of its deficit over tables includes 0.
- **Pick:** we pick the fastest tie of each kind, based on its median CPU seconds per C2ST in each bin of p, averaged over the bins.

The arms read every problem by the other fold's picks:

- **Draw count:** the first 500 draws of each chain, against their own nulls.
- **Timing:** three C2STs on 4,000 vs. 4,000 draws from a normal with the problem's mean and covariance.
- **Sparse:** one SD per problem, drawn at random and perturbed alone by the eight marginal perturbations, permute and shrink, against the main run's nulls.

## Results

### The picks

Both folds pick the same MLP and the same RF, and the same rule picks them again on all 999 problems.

- **MLP:** scikit-learn's default network at a learning rate of 3e-3, with a score of 54.80 at 8.41 CPU seconds per C2ST on all problems.
- **RF:** scikit-learn's default RF with leaves of at least 5 draws, with a score of 56.58 at 3.82 CPU seconds per C2ST on all problems.

The RF scores best on both halves, and the MLP scores best on half 1 (55.29 at 8.41 seconds).
On half 0, sbibm's network (10 units per parameter, two layers) scores best (54.72 at 49.19 seconds), and the MLP (54.30 at 8.41 seconds) is the fastest of the 9 ties.
On all problems, scikit-learn's default RF falls short (54.68 at 4.34 seconds, a deficit of 1.90 with interval 1.13 to 2.65), and so does its default network (52.88 at 8.85 seconds, a deficit of 1.92 with interval 0.71 to 3.12).

### The test

The [forms notebook](../forms/forms.ipynb) shows the test's verdicts and CPU seconds.
The RF wins more perturbations in the suite and stays the default of `agreement.c2st`.
The MLP wins some and stays as an argument.

### The arms

The table below lists each perturbation and subgroup in which an arm reads otherwise than the test.
Each cell names the better classifier, or reads equivalent or inconclusive.

| perturbation | subgroup | test | draw count | sparse |
|---|---|---|---|---|
| shift | suite | inconclusive | inconclusive | equivalent |
| shift | p 16-198 | inconclusive | inconclusive | RF |
| deflate | p 6-15 | inconclusive | RF | inconclusive |
| sharpen | p 2-5 | inconclusive | RF | inconclusive |
| skew | p 2-5 | inconclusive | RF | inconclusive |
| permute | p 2-5 | MLP | MLP | inconclusive |
| permute | p 16-198 | MLP | inconclusive | inconclusive |
| shrink | p 2-5 | MLP | MLP | inconclusive |
| shrink | p 16-198 | MLP | MLP | inconclusive |
| stuck | p 2-5 | RF | inconclusive | not run |

In the suite, the arms read otherwise only on shift, which the sparse arm reads as equivalent.
Thus, the RF stays the default under either arm.
The MLP loses its lead on permute and shrink in the smallest and the largest bin of p when a single SD is perturbed.

The table below gives the median CPU seconds per C2ST in the timing arm.

| classifier | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| RF | 7.42 | 6.97 | 7.96 | 12.41 |
| MLP | 15.77 | 5.34 | 17.19 | 20.16 |

The MLP takes more CPU time than the RF in the suite, but less at p 2-5, unlike in the test.
