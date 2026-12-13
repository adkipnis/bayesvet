# The tuning of C2ST's classifiers

[`tuning.py`](tuning.py) tunes the two classifiers of the classifier two-sample test (C2ST), the multilayer perceptron (MLP) and the random forest, on 999 of the 1,000 problems of MixedBench's suite 1.1, and it tests them against each other.
Every choice below was fixed before the first run (#22), and [`setup.json`](setup.json) records it.
The study drops problem 359 (`github_sigrist2023/data/airbnb.csv.gz/1`), the suite's largest (p 198), for every candidate, since the changes of four networks would outlast the run there.
The drop came after the nulls and before any change was scored, so `setup.json` still lists the problem.
The script's docstring gives its steps and commands.
The table of each round stays beside it, ignored by git, while `out_of_fold.parquet` keeps the rows of each problem's out-of-fold picks.

## Design

- **Folds:** two halves of the problems, grouped by table (a problem's id without its last part) and stratified by bin of p.
- **Out of fold:** each fold picks on its own half, and every problem is read by the other fold's picks.
- **Networks:** the 16 of #19's grid, and scikit-learn's default network at a learning rate of 5e-4 or 3e-3 or a batch of 64 or 512.
- **Forests:** scikit-learn's default, 500 trees, every parameter per split, leaves of 5, and 500 trees with leaves of 5.
- **Changes:** the twelve of the [forms experiment](../forms/forms.ipynb) at 82 sizes, its grid and the 10 sizes of its extension.
- **Bound:** a candidate above 180 CPU seconds per C2ST at the 90th percentile of a bin of p scores no change.
- **Score:** a candidate's detections averaged over the sizes of each change, then over the changes, the problems of each bin of p and the bins.
- **Ties:** a candidate ties with the best of its kind while the 95% paired bootstrap interval of its deficit, over tables, includes 0.
- **Pick:** the fastest tie of each kind, by its median CPU seconds per C2ST in each bin of p, averaged over the bins.
- **Release:** the pick that the same rule makes on all 999 problems.
- **Verdicts:** the rules of the forms experiment with its 5-point margin, on each problem's out-of-fold picks, over all 82 sizes.
- **Default:** the classifier that wins more changes in the suite, or the cheaper one at a tie.
- **Argument:** the other classifier stays as an argument if it wins some change in the suite, else it drops.

The arms read every problem by the other fold's picks:

- **Draw count:** the first 500 draws of each chain, against their own nulls.
- **Timing:** three C2STs on 4,000 vs. 4,000 draws from a normal with the problem's mean and covariance.
- **Sparse:** one SD per problem, drawn at random and changed alone by the eight marginal changes, permute and shrink, against the main run's nulls.
