[![CI](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesvet)](https://pypi.org/project/bayesvet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021953.svg)](https://doi.org/10.5281/zenodo.25021953)

# BayesVet

BayesVet scores the draws of a Bayesian method (e.g. MCMC, variational
or amortized inference) on three panels:
- `agreement` scores against a reference posterior,
- `correctness` scores against a simulated ground truth,
- `prediction` scores against observed outcomes.

BayesVet is built for efficiently evaluating Bayesian inference methods over many datasets. It is lightweight and blazingly fast.

## When to use
[scikit-learn](https://github.com/scikit-learn/scikit-learn) is a general toolkit for machine learning built on [SciPy](https://github.com/scipy/scipy).
[ArviZ](https://github.com/arviz-devs/arviz) is a general toolkit for evaluating Bayesian models.
BayesVet builds on `scipy.stats`, `sklearn`, `arviz-stats` or follows their steps for many of the scores.
It also adds a C2ST, null-tests, coverage error, the Brier score and the AUC, which ArviZ does not offer (in its [v1.3.0](https://github.com/arviz-devs/arviz/releases/tag/v1.3.0)).

## Install

```
pip install bayesvet
```

## Panels

**Agreement** scores a method's draws against a reference's draws, by the Wasserstein-1 distance,
the mean difference, the sigma ratio and a classifier two-sample test (C2ST). A null from chain
splits or permutations gives each score its floor.

```python
import numpy as np
from bayesvet import agreement, nulls

rng = np.random.default_rng(0)
chains = rng.normal(size=(4, 500, 2))  # a reference sampler: 4 chains of 500 draws, 2 parameters
reference = np.concatenate(chains)
candidate = rng.normal(0.2, 1.2, size=(1000, 2))  # a method's draws, shifted and too wide

agreement.wasserstein(candidate, reference)  # [0.27 0.27], in reference SDs
nulls.chain_split_null(agreement.wasserstein, chains)  # [0.06 0.06], the floor
agreement.c2st(candidate, reference, rng)  # 0.56, where 0.5 is a perfect match
```

**Correctness** scores posteriors against the ground truth over many simulated datasets, by
simulation-based calibration (SBC) with simultaneous bands, the coverage of credible intervals and
the recovery of the posterior mean.

```python
from bayesvet import correctness

means = rng.normal(size=(500, 2))  # 500 simulated datasets
ground_truth = means + rng.normal(size=(500, 2))  # drawn from a posterior with SD 1
draws = means[:, None] + 0.5 * rng.normal(size=(500, 1000, 2))  # an overconfident method

ranks = correctness.fractional_ranks(draws, ground_truth)
correctness.coverage_error(ranks)  # [-0.31 -0.31], intervals too narrow
correctness.nrmse(draws, ground_truth)  # [0.69 0.72]
```

**Prediction** scores predictive draws or a pointwise log-likelihood against observed outcomes, by
the log score with PSIS-LOO, the continuous ranked probability score (CRPS), the probability
integral transform (PIT) and the error of the predictive mean (e.g. RMSE, AUC).

```python
from scipy import stats
from bayesvet import prediction

outcomes = rng.normal(size=(100, 50))  # 100 datasets of 50 outcomes
mu = 0.1 * rng.normal(size=(100, 1000, 1))  # posterior draws of each dataset's mean
log_likelihood = stats.norm.logpdf(outcomes[:, None], loc=mu)
replications = rng.normal(loc=mu, size=(100, 1000, 50))

prediction.loo(log_likelihood).nll.mean()  # 1.44
prediction.crps(replications, outcomes).mean()  # 0.57
prediction.coverage_error(prediction.pit(replications, outcomes, rng)).mean()  # -0.00
```


## License

[Apache-2.0](https://github.com/adkipnis/bayesvet/blob/main/LICENSE).
