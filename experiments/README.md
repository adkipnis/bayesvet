# Experiments

These are the studies on which a design decision rests, or which are reported elsewhere.
Each notebook runs from one seed and writes its figures beside itself:

```
uv run --group experiments jupyter nbconvert --execute --to notebook --inplace experiments/<dir>/<name>.ipynb
```

Reproducibility: A rerun from the repository root matches them at the commit on which they were run originally.

| experiment | question | finding |
|---|---|---|
| [`pit-distance`](pit-distance/pit-distance.ipynb) | What does the PIT distance tell about two posteriors' draws that W1 does not, and vice versa? | The PIT distance tells how much of the mass is off, on one scale and against one null for every parameter. W1 tells how far it is off, which matters once the samples barely overlap or a small share sits far out. |
| [`forms`](forms/forms.ipynb) | Which classifier should C2ST use, and does the PIT distance add anything to W1, once both methods of a pair face one rule on twelve changes? | The PIT distance leaves, since it is better than W1 on no change. All three classifiers stay, the forest for a marginal's shape, sbibm's network for a broken dependence of at most five parameters and BayesFlow's network for a shift. |
