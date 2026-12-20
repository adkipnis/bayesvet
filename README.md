<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/adkipnis/bayesvet/main/docs/logo/bayesvet-dark.png">
    <img alt="BayesVet" src="https://raw.githubusercontent.com/adkipnis/bayesvet/main/docs/logo/bayesvet.png" width="345">
  </picture>
</h1>

[![CI](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesvet)](https://pypi.org/project/bayesvet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021953.svg)](https://doi.org/10.5281/zenodo.25021953)

BayesVet scores the draws of a Bayesian method (e.g. MCMC, variational
or amortized inference) on three panels:
- `agreement` scores against a reference posterior,
- `correctness` scores against a simulated ground truth,
- `prediction` scores against observed outcomes.

For each score on draws, you can also pass weights (e.g. from importance sampling).

BayesVet is built for efficiently evaluating Bayesian inference methods over many datasets.<br>It is lightweight and blazingly fast.

## Panels

**Agreement** offers the signed mean difference, the sigma ratio, the Wasserstein-1 distance (W1),
the probability integral transform (PIT) distance, and a classifier two-sample test (C2ST). A null
from chain splits, random splits or permutations gives each its floor.

```python
import numpy as np
from bayesvet import agreement, nulls

rng = np.random.default_rng(0)
# a reference sampler on 3 datasets: 4 chains of 500 draws of 2 params each
chains = rng.normal(size=(3, 4, 500, 2))
reference = chains.reshape(3, 2000, 2)
candidate = rng.normal(0.2, 1.2, size=(3, 1000, 2))  # a method's draws (shifted and too wide)

agreement.w1_distance(candidate, reference)  # [[0.25 0.24] ...], in reference SDs
nulls.chain_split_null(agreement.w1_distance, chains)  # [[0.06 0.06] ...], W1's floor
agreement.c2st(candidate, reference, rng)  # AUC = [0.56 0.57 0.55], consolidating the difference
```

**Correctness** offers simulation-based calibration (SBC) with simultaneous bands, the coverage of
credible intervals and the recovery of the posterior mean.

```python
from bayesvet import correctness

means = rng.normal(size=(500, 2))  # 500 simulated datasets
ground_truth = means + rng.normal(size=(500, 2))  # drawn from a posterior with SD 1
draws = means[:, None] + 0.5 * rng.normal(size=(500, 1000, 2))  # an overconfident method

ranks = correctness.fractional_ranks(draws, ground_truth)
correctness.coverage_error(ranks)  # [-0.33 -0.25], both intervals too narrow
correctness.nrmse(draws, ground_truth)  # [0.72 0.67]
```

**Prediction** offers the log score with PSIS-LOO, the continuous ranked probability score
(CRPS), the probability integral transform (PIT) and the error of the predictive mean (e.g. RMSE,
AUC). It reads predictive draws or a pointwise log-likelihood.

```python
from scipy import stats
from bayesvet import prediction

outcomes = rng.normal(size=(100, 50))  # 100 datasets of 50 outcomes
mu = 0.1 * rng.normal(size=(100, 1000, 1))  # posterior draws of each dataset's mean
log_likelihood = stats.norm.logpdf(outcomes[:, None], loc=mu)
replications = rng.normal(loc=mu, size=(100, 1000, 50))

prediction.loo(log_likelihood).nll.mean()  # 1.43
prediction.crps(replications, outcomes).mean()  # 0.56
```

## Install

```
pip install bayesvet
```

`pip install bayesvet[plotting]` adds the plots of each panel's scores, which an
[example notebook](https://github.com/adkipnis/bayesvet/blob/main/examples/plotting.ipynb)
draws for an exact and an overconfident method.

## Related libraries

- [scikit-learn](https://github.com/scikit-learn/scikit-learn) is a general toolkit for machine
learning built on [SciPy](https://github.com/scipy/scipy).
- [ArviZ](https://github.com/arviz-devs/arviz) is a general toolkit for evaluating Bayesian models.

BayesVet calls them for many of its scores, or follows their steps in less time or memory, and adds
diagnostics (e.g. C2ST, SBC and the nulls).

- [sbi](https://github.com/sbi-dev/sbi) and [BayesFlow](https://github.com/bayesflow-org/bayesflow)
also ship diagnostics of their own (e.g. C2ST, SBC), but need PyTorch or Keras.

BayesVet scores the draws of any method without either dependency, and experimentally backs up
its choices.

## Experiments

Four scripted studies in [`experiments/`](https://github.com/adkipnis/bayesvet/blob/main/experiments/README.md)
back the design decisions in BayesVet. Each experiment is rerunnable from fixed seeds:

- **[Forms](https://github.com/adkipnis/bayesvet/blob/main/experiments/forms/forms.ipynb):**
  carefully checks which `agreement` score is best for detecting certain types of differences between two posteriors.
- **[Tuning](https://github.com/adkipnis/bayesvet/blob/main/experiments/tuning/README.md):**
  settles which settings each classifier takes to offer an optimally sensitive C2ST.
- **[Efficiency](https://github.com/adkipnis/bayesvet/blob/main/experiments/efficiency/efficiency.ipynb):**
  tests how much faster or leaner some reimplemented scores are, compared to their counterparts in `arviz-stats` and `scipy`.
- **[PIT distance](https://github.com/adkipnis/bayesvet/blob/main/experiments/pit-distance/pit-distance.ipynb):**
  compares the Wasserstein distance with a metric based on the PIT, and shows where both are closely related and where they differ.

## License

[Apache-2.0](https://github.com/adkipnis/bayesvet/blob/main/LICENSE).
