"""Agreement scores a candidate's draws against a reference's draws,
by their marginals and their joint posterior.

Each difference names the metric that detects it best as a marginal change,
then the C2ST that detects it best as a joint change (verdicts in experiments/forms):
- location: the mean difference (or W1); MLP-C2ST
- spread: the sigma ratio; RF-C2ST
- bulk shape: W1; RF-C2ST
- tails: W1; RF-C2ST
- asymmetry: W1; RF-C2ST
- broken correlations: none; MLP-C2ST
- curved dependence: none; MLP-C2ST
- stuck chain: W1; RF-C2ST
"""

from bayesvet.agreement.joint import Classifier, c2st
from bayesvet.agreement.marginals import correlation, mean_difference, sigma_ratio, wasserstein

__all__ = [
    'Classifier',
    'c2st',
    'correlation',
    'mean_difference',
    'sigma_ratio',
    'wasserstein',
]
