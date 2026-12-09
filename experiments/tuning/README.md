# The tuning of C2ST's classifiers

[`tuning.py`](tuning.py) tunes the two classifiers of the classifier two-sample test (C2ST) on 799 of the 1,000 problems of MixedBench's suite 1.1, and it tests them against each other on the other 201.
The split is stratified by bin of the number of parameters p.
The script's docstring gives its steps and commands, and its tables stay beside it, ignored by git.

## The perceptron

The grid crossed two widths (100 units, or 10 per parameter), two depths (one or two layers) and the training schedules of sbibm, scikit-learn, sbi and BayesFlow into 16 networks.
Four variants of the first pick, scikit-learn's default network, changed its learning rate to 5e-4 or 3e-3 or its batch to 64 or 512.
Each network scored permuted rows, shrunk correlations and the copula against its own nulls, by the rule of the [forms experiment](../forms/forms.ipynb).
Its score was its share of detections, averaged over the problems of each bin of p and then over the bins.
Its speed was its median CPU seconds per C2ST in each bin of p, averaged over the bins.
A network tied with the best while the 95% bootstrap interval of its deficit stayed within 5 points, and the tuning picked the fastest of the ties.
Every network stayed within the bound of 180 CPU seconds per C2ST at the 90th percentile of each bin of p.

- **Pick:** scikit-learn's default network at a learning rate of 3e-3, with a score of 50.37 and a deficit of 0.17 to the best (interval -1.09 to 1.40), at a speed of 8.24 CPU seconds.
- **Best:** the same network with batches of 64, with a score of 50.54 at 16.26 CPU seconds.
- **sbibm's network:** a score of 48.92 at 45.64 CPU seconds.
- **BayesFlow's schedule:** a score of 39.35 at most.

## The forest

A pilot tuned the forest on 70 of the tuning's problems in each bin of p.
It scored scikit-learn's default forest and three changes of it alone, each a published default: 500 trees (ranger's), every parameter per split (bagging) and leaves of at least 5 draws (ranger's and randomForest's for regression).
The pilot then combined the two changes that beat the default, and it read every forest by the perceptron's score, speed and ties.

- **Pick:** leaves of at least 5 draws, with a score of 41.96 and a deficit of 0.16 to the best (interval -1.08 to 1.43), at a speed of 3.88 CPU seconds.
- **Best:** 500 trees with leaves of 5, with a score of 42.12 at 19.21 CPU seconds.
- **Default:** a score of 39.79 and a deficit of 2.33 (interval 0.77 to 3.89), at 4.41 CPU seconds.

The rule fixed before the pilot kept the default if it tied with the best, which it did.
After reading the result, the pick followed the perceptron's rule instead, so that both classifiers are tuned alike.

## Held-out test

The test read the perceptron's pick against the forest's pick on all twelve changes of the forms experiment, by its rules.
A rule fixed before the test kept sbibm's network as the perceptron if the pick was better than the forest on no change, which did not happen.
Against scikit-learn's default forest, which the test read first, the perceptron was also better on shrunk correlations in the suite.

**`mlp` vs. `forest` on the 201 held-out problems**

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
