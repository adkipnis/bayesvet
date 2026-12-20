"""Plotting draws the outputs of the panels, each onto one matplotlib Axes."""

from bayesvet.plotting.agreement import agreement, distance
from bayesvet.plotting.correctness import coverage, recovery, sbc
from bayesvet.plotting.layout import comparison, legend
from bayesvet.plotting.prediction import pit, predictive_check

__all__ = [
    'agreement',
    'comparison',
    'coverage',
    'distance',
    'legend',
    'pit',
    'predictive_check',
    'recovery',
    'sbc',
]
