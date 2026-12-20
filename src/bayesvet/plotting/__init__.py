"""Plotting draws the outputs of the panels, each onto one matplotlib Axes."""

from bayesvet.plotting.agreement import distance, location_scale, marginal
from bayesvet.plotting.correctness import coverage, recovery, sbc
from bayesvet.plotting.layout import comparison, legend
from bayesvet.plotting.prediction import pit, predictive_check

__all__ = [
    'comparison',
    'coverage',
    'distance',
    'legend',
    'location_scale',
    'marginal',
    'pit',
    'predictive_check',
    'recovery',
    'sbc',
]
