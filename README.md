[![CI](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/bayesvet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesvet)](https://pypi.org/project/bayesvet/)

# BayesVet

BayesVet scores the draws of a Bayesian method (e.g. Markov chain Monte Carlo (MCMC), variational
or amortized inference) against a reference posterior, the ground truth or observed outcomes.

> **Pre-alpha.** Release 0.0.1 holds no code yet. Agreement comes first, and an experiment settles
> the forms of its metrics before 1.0.

## Panels

- **Agreement:** a method's draws against a reference's draws, by the Wasserstein-1 distance, the
  mean difference, the sigma ratio, the probability integral transform (PIT) distance and a
  classifier two-sample test (C2ST), each beside a null from chain splits or permutations.
- **Correctness:** the calibration and recovery of posteriors against the ground truth, over many
  simulated datasets.
- **Prediction:** predictive draws or a pointwise log-likelihood against observed outcomes.

BayesVet takes NumPy arrays with the draws on axis -2 and returns numbers.
It knows no model, likelihood or prior, so a model's statistics stay with the caller, and ArviZ
computes the sampler diagnostics.

## Install

```
pip install bayesvet
```

## Contributing

Issues and pull requests are welcome, as
[`CONTRIBUTING.md`](https://github.com/adkipnis/bayesvet/blob/main/CONTRIBUTING.md) describes.

## License

[Apache-2.0](https://github.com/adkipnis/bayesvet/blob/main/LICENSE).
