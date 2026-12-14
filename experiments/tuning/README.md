# The tuning of C2ST's classifiers

[`tuning.py`](tuning.py) compares two classifiers of the C2ST: the multilayer perceptron (MLP) and the random forest (RF). It tunes them on 999 problems of MixedBench's suite 1.1 and tests them against each other, using 2-fold cross-validation. Every choice below was fixed before the first run (#22); [`setup.json`](setup.json) records it.

## Design

- **Folds:** two halves of the problems, grouped by table (a problem's id without its last part) and stratified by bin of p.
- **Out of fold:** each fold picks the best classifier on its own half, then the choice is validated on the other half.
- **Networks:** we test the 16 configurations of #19's grid, and scikit-learn's default network at a learning rate of 5e-4 or 3e-3 or a batch of 64 or 512.
- **Forests:** we test scikit-learn's default, 500 trees, every parameter per split, leaves of 5, and 500 trees with leaves of 5.
- **Bound:** we exclude classifiers that take above 180 CPU seconds per C2ST at the 90th percentile of a bin of p.
- **Score:** a candidate's detections are averaged over the sizes of each change, then over the changes, the problems of each bin of p and the bins.
- **Ties:** a candidate ties with the best of its kind if the 95% paired bootstrap interval of its deficit over tables includes 0.
- **Pick:** we pick the fastest tie of each class, based on its median CPU seconds per C2ST in each bin of p, averaged over the bins.

The arms read every problem by the other fold's picks:

- **Draw count:** the first 500 draws of each chain, against their own nulls.
- **Timing:** three C2STs on 4,000 vs. 4,000 draws from a normal with the problem's mean and covariance.
- **Sparse:** one SD per problem, drawn at random and changed alone by the eight marginal changes, permute and shrink, against the main run's nulls.

## Results

### The picks

Both folds pick the same network and the same forest, and the same rule picks them again on all 999 problems.

- **MLP:** scikit-learn's default network at a learning rate of 3e-3, with a score of 54.80 at 8.41 CPU seconds per C2ST on all problems.
- **Forest:** scikit-learn's default forest with leaves of at least 5 draws, with a score of 56.58 at 3.82 CPU seconds per C2ST on all problems.

The forest scores best on both halves, and the MLP scores best on half 1 (55.29 at 8.41 seconds).
On half 0, sbibm's network (10 units per parameter, two layers) scores best (54.72 at 49.19 seconds), and the MLP (54.30 at 8.41 seconds) is the fastest of the 9 ties.
On all problems, scikit-learn's default forest falls short (54.68 at 4.34 seconds, a deficit of 1.90 with interval 1.13 to 2.65), and so does its default network (52.88 at 8.85 seconds, a deficit of 1.92 with interval 0.71 to 3.12).

### The test

The [forms notebook](../forms/forms.ipynb) shows the test's verdicts and CPU seconds.
In the suite, the forest wins flatten, sharpen, heavier, lighter and skew, and the MLP wins permute, shrink and copula. Thus, the forest stays the default of `agreement.c2st`, and the MLP stays as an argument.

### The arms

The table below lists each change and subgroup in which an arm reads otherwise than the test.
Each cell names the better classifier, or reads equivalent or inconclusive.

| change | subgroup | test | draw count | sparse |
|---|---|---|---|---|
| shift | suite | inconclusive | inconclusive | equivalent |
| shift | p 16-198 | inconclusive | inconclusive | forest |
| deflate | p 6-15 | inconclusive | forest | inconclusive |
| sharpen | p 2-5 | inconclusive | forest | inconclusive |
| skew | p 2-5 | inconclusive | forest | inconclusive |
| permute | p 2-5 | MLP | MLP | inconclusive |
| permute | p 16-198 | MLP | inconclusive | inconclusive |
| shrink | p 2-5 | MLP | MLP | inconclusive |
| shrink | p 16-198 | MLP | MLP | inconclusive |
| stuck | p 2-5 | forest | inconclusive | not run |

In the suite, the arms read otherwise only on shift, which the sparse arm reads as equivalent.
Thus, the forest stays the default under either arm.
The MLP loses its lead on permute and shrink in the smallest and the largest bin of p when a single SD changes.

The table below gives the median CPU seconds per C2ST in the timing arm.

| classifier | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| forest | 7.42 | 6.97 | 7.96 | 12.41 |
| MLP | 15.77 | 5.34 | 17.19 | 20.16 |

The MLP takes more CPU time than the forest in the suite, but less at p 2-5, unlike in the test.
