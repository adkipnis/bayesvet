"""Prediction scores a method's predictive distribution against observed outcomes."""

from bayesvet.prediction.draws import (
    absolute_coverage_error,
    coverage,
    coverage_error,
    crps,
    pit,
    predictive_p_value,
)
from bayesvet.prediction.likelihood import Loo, elpd, loo, nll
from bayesvet.prediction.means import auc, brier, r2, rmse

__all__ = [
    'Loo',
    'absolute_coverage_error',
    'auc',
    'brier',
    'coverage',
    'coverage_error',
    'crps',
    'elpd',
    'loo',
    'nll',
    'pit',
    'predictive_p_value',
    'r2',
    'rmse',
]
