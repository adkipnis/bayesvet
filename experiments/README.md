# Experiments

These are the studies on which a design decision rests, or which are reported elsewhere.
Each notebook runs from fixed seeds and writes its figures beside itself:

```
uv run --group experiments jupyter nbconvert --execute --to notebook --inplace experiments/<dir>/<name>.ipynb
```

A rerun from the repository root matches a notebook's outputs at the commit on which it last ran.
The forms notebook reads its scores from `scores.parquet`, which `run.sbatch` computes on a cluster.

| experiment | question | finding |
|---|---|---|
| [`pit-distance`](pit-distance/pit-distance.ipynb) | What does the PIT distance tell about two posteriors' draws that W1 does not, and vice versa? | The PIT distance tells how much of the mass is off, on one scale and against one null for every parameter. W1 tells how far it is off, which matters once the samples barely overlap or a small share sits far out. |
| [`forms`](forms/forms.ipynb) | Which classifier should the classifier two-sample test (C2ST) train, and does the PIT distance add anything to W1? | The PIT distance leaves, since it is better than W1 on no perturbation. Both tuned classifiers stay: the forest for the shape of a marginal, and the multilayer perceptron (MLP) for a broken dependence. |
| [`tuning`](tuning/README.md) | Which settings should each classifier of C2ST take? | The MLP takes scikit-learn's default at a learning rate of 3e-3, and the forest takes leaves of at least 5 draws, each the fastest setting that ties with the best. On held-out problems, the MLP stays better on some joint perturbations and the forest on the shape of a marginal. |
