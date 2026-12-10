[![CI](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesvet)](https://pypi.org/project/bayesvet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021953.svg)](https://doi.org/10.5281/zenodo.25021953)

# BayesVet

BayesVet scores the draws of a Bayesian method (e.g. MCMC, variational
or amortized inference) against a reference posterior, the ground truth or observed outcomes.

## Panels

- **Agreement:** a method's draws against a reference's draws, by the Wasserstein-1 distance, the
  mean difference, the sigma ratio and a classifier two-sample test (C2ST), each beside a null
  from chain splits or permutations.
- **Correctness:** the calibration and recovery of posteriors against the ground truth, over many
  simulated datasets.
- **Prediction:** predictive draws or a pointwise log-likelihood against observed outcomes.

> **Beta.** Release 0.2 scores agreement and correctness. Prediction comes next.

## Install

```
pip install bayesvet
```

## License

[Apache-2.0](https://github.com/adkipnis/bayesvet/blob/main/LICENSE).
