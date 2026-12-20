"""Plotting draws the outputs of the panels, each onto one matplotlib Axes."""

from bayesvet.plotting.agreement import distance, location_scale, marginal
from bayesvet.plotting.correctness import coverage, posterior_pit, recovery
from bayesvet.plotting.layout import comparison, legend
from bayesvet.plotting.prediction import predictive_check, predictive_pit

__all__ = [
    'comparison',
    'coverage',
    'distance',
    'legend',
    'location_scale',
    'marginal',
    'posterior_pit',
    'predictive_check',
    'predictive_pit',
    'recovery',
]
