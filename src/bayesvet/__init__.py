"""BayesVet scores the draws of a Bayesian method against a reference posterior,
the ground truth or observed outcomes.
"""

from bayesvet import agreement, correctness, nulls

__all__ = ['agreement', 'correctness', 'nulls']
