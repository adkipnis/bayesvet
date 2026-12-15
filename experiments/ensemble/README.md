# The ensemble of C2ST's classifiers

[`ensemble.py`](ensemble.py) tests an ensemble of the two classifiers of the classifier two-sample test (C2ST) against each of them: the random forest (RF) and the multilayer perceptron (MLP).
It runs on the same 999 problems of MixedBench's suite 1.1 as the [tuning](../tuning/README.md), with the same draws, folds and seeds.
Every choice below was [fixed before the first run](https://github.com/adkipnis/bayesvet/issues/45), and [`setup.json`](setup.json) records it.

## Design

- **Ensemble:** a soft vote with equal weights (i.e. the mean of the probabilities of RF and the MLP), as in scikit-learn's `VotingClassifier`.
- **Members:** the tuning's picks (RF with leaves of at least 5 draws, and the MLP at a learning rate of 3e-3).
- **Fits:** we fit each member once in each of the five folds, and read all three AUCs off the same probabilities.
- **CPU time:** timed per member and summed for the ensemble.
- **Pairing check:** the count of AUCs of RF and the MLP that differ from their rows in the tuning, and of detections that flip.
- **Verdicts:** the ensemble vs. RF and the ensemble vs. the MLP, in the suite and in each bin of p, by the rules of the [forms experiment](../forms/forms.ipynb).
- **Arms:** the draw count, sparse and timing arms of the tuning.

The outcome follows the rules of the tuning's test:

| outcome | when |
|---|---|
| default | the ensemble wins more perturbations in the suite against RF than RF wins against it |
| option | else, if the ensemble beats both RF and the MLP on some perturbation in the suite |
| dropped | else |

## Results

### The outcome

We drop the ensemble.
In the suite, it ties with RF at three perturbations each.
Thus, RF stays the default.
Against the MLP, it wins five perturbations and loses none, but it beats both members on no perturbation.

Each cell of the table below names the better classifier on a perturbation in the suite, or reads equivalent or inconclusive.

| perturbation | vs. RF | vs. the MLP |
|---|---|---|
| shift | inconclusive | inconclusive |
| inflate | inconclusive | inconclusive |
| deflate | inconclusive | inconclusive |
| flatten | RF | ensemble |
| sharpen | RF | ensemble |
| heavier | inconclusive | ensemble |
| lighter | RF | ensemble |
| skew | inconclusive | ensemble |
| permute | ensemble | equivalent |
| shrink | ensemble | inconclusive |
| copula | ensemble | inconclusive |
| stuck | inconclusive | inconclusive |

The ensemble takes a median of 11.43 CPU seconds per C2ST in the suite, against 3.02 for RF and 8.30 for the MLP.
In every bin of p, each classifier stays within 10 times the cheapest, so all wins count.

### The pairing check

In every round, the AUCs of RF and the MLP match their rows in the tuning, so no detection flips.

### The arms

The table below lists each perturbation in the suite on which an arm reads otherwise than the test.
The sparse arm runs neither copula nor stuck.

| perturbation | pair | test | draw count | sparse |
|---|---|---|---|---|
| deflate | vs. RF | inconclusive | equivalent | inconclusive |
| inflate | vs. RF | inconclusive | equivalent | inconclusive |
| sharpen | vs. RF | RF | inconclusive | inconclusive |
| skew | vs. RF | inconclusive | RF | inconclusive |
| deflate | vs. the MLP | inconclusive | ensemble | inconclusive |
| inflate | vs. the MLP | inconclusive | ensemble | inconclusive |
| shift | vs. the MLP | inconclusive | equivalent | equivalent |
| shrink | vs. the MLP | inconclusive | inconclusive | equivalent |

The ensemble stays dropped under either arm.
Against RF, it ties at three perturbations each in the draw count arm and at two each in the sparse arm.
It beats both members on no perturbation in either arm.

The table below gives the median CPU seconds per C2ST in the timing arm.

| classifier | suite | p 2-5 | p 6-15 | p 16-198 |
|---|---|---|---|---|
| ensemble | 22.90 | 12.23 | 25.26 | 32.22 |
| RF | 7.18 | 6.78 | 7.57 | 12.21 |
| MLP | 15.62 | 5.21 | 17.18 | 19.70 |
