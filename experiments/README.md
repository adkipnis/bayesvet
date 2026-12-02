# Experiments

These are the studies on which a design decision rests, or which are reported elsewhere.
Each notebook runs from one seed and writes its figures beside itself:

```
uv run --group experiments jupyter nbconvert --execute --to notebook --inplace experiments/<dir>/<name>.ipynb
```

Reproducibility: A rerun from the repository root matches them at the commit on which they were run originally.

| experiment | question | finding |
|---|---|---|
| [`pit-distance`](pit-distance/pit-distance.ipynb) | How does the PIT distance relate to W1, and which of its properties hold on draws? | Both integrate the gap between the distribution functions, W1 along the parameter and the PIT distance along the probability of both samples. So the PIT distance is bounded, symmetric without ties and unchanged by a monotone transform, but it stops at 1 once the samples are disjoint. |
