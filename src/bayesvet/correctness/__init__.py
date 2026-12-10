"""correctness scores the posteriors of many simulated datasets against the ground truth they
were drawn from: calibration by where the ground truth falls within each posterior, recovery by
each posterior's mean and SD.
"""

from bayesvet.correctness.calibration import (
    Bands,
    absolute_coverage_error,
    coverage,
    coverage_error,
    fractional_ranks,
    simultaneous_bands,
)
from bayesvet.correctness.recovery import bias, contraction, correlation, nrmse, rmse, z_score

__all__ = [
    'Bands',
    'absolute_coverage_error',
    'bias',
    'contraction',
    'correlation',
    'coverage',
    'coverage_error',
    'fractional_ranks',
    'nrmse',
    'rmse',
    'simultaneous_bands',
    'z_score',
]
