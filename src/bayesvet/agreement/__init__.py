"""Agreement scores a candidate's draws against a reference's, by marginals and jointly."""

from bayesvet.agreement.joint import Classifier, c2st
from bayesvet.agreement.marginals import (
    correlation,
    mean_difference,
    pit_distance,
    sigma_ratio,
    wasserstein,
)

__all__ = [
    'Classifier',
    'c2st',
    'correlation',
    'mean_difference',
    'pit_distance',
    'sigma_ratio',
    'wasserstein',
]
