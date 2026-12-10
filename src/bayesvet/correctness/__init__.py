"""Correctness scores a method's posteriors against the ground truth of many simulated datasets,
by their calibration and their recovery.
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
