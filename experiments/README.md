# Experiments

These are the studies on which a design decision rests, or which are reported elsewhere.
Each notebook runs from fixed seeds and writes its figures beside itself:

```
uv run --group experiments jupyter nbconvert --execute --to notebook --inplace experiments/<dir>/<name>.ipynb
```

A rerun from the repository root matches a notebook's outputs at the commit on which it last ran.
The forms notebook reads its scores from `scores.parquet`, which `run.sbatch` computes on a cluster, and its tails from `tails.csv`, which `tails.py` writes.
The pit-distance notebook reads the power of both distances from `power.csv`, which `power.py` writes.
The efficiency notebook reads the records that its four scripts append, `<study>.jsonl`.

| experiment | question | finding |
|---|---|---|
| [`pit-distance`](pit-distance/pit-distance.ipynb) | What does the PIT distance tell about two posteriors' draws that W1 does not, and vice versa? | The PIT distance tells how unevenly the reference's draws fall across the candidate's quantiles, on one scale and against one null for every parameter. W1 tells how far the draws are off, which matters once the samples barely overlap or a small share sits far out. W1 is the default, but the PIT distance detects a shift more often if a marginal has a very long tail or separated modes. |
| [`forms`](forms/forms.ipynb) | Which classifier should the classifier two-sample test (C2ST) train, and does the PIT distance add anything to W1? | The PIT distance is better than W1 on no perturbation of these posteriors, so agreement recommends W1. Both tuned classifiers stay: the random forest (RF) for the shape of a marginal, and the multilayer perceptron (MLP) for a broken dependence. |
| [`tuning`](tuning/README.md) | Which settings should each classifier of C2ST take? | Each classifier takes the fastest setting that ties with the best on either half of the problems: a learning rate of 3e-3 for the MLP, and leaves of at least 5 draws for the RF. Read with the settings tuned on the other half, the MLP is better on the three joint perturbations and the RF on the shape of a marginal, so the RF is the default. |
| [`ensemble`](ensemble/README.md) | Does an ensemble that averages the probabilities of C2ST's two classifiers detect more than each alone? | The ensemble leaves, since it ties with the RF in the suite and beats both classifiers on no perturbation. It is never worse than the MLP, but against the RF it is better on the three joint perturbations and worse on a flatter or sharper bulk and lighter tails. |
| [`efficiency`](efficiency/efficiency.ipynb) | Do the predictive scores run faster or in less memory on chunks of outcomes than through arviz-stats and scipy, with the same numbers? | PSIS-LOO runs 3.5 to 7.2 times faster, the PIT takes at most 0.128 GB against up to 7.298 GB, and the log-sum-exp at most 0.256 GB against up to 6.274 GB, each with the library's numbers. The CRPS runs only 1.1 to 1.3 times faster and stays with arviz-stats. |
