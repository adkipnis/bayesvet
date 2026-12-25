"""Plotting visualizes the outputs of the panels, or scores the draws first, on one matplotlib
Axes each.
"""

from bayesvet.plotting.agreement import (
    distance_from_scores,
    location_scale,
    location_scale_from_scores,
    marginal,
    w1_distance,
)
from bayesvet.plotting.correctness import (
    coverage_from_scores,
    posterior_coverage,
    posterior_pit,
    posterior_pit_from_scores,
    recovery,
    recovery_from_scores,
)
from bayesvet.plotting.layout import comparison, legend
from bayesvet.plotting.prediction import (
    predictive_check,
    predictive_check_from_scores,
    predictive_coverage,
    predictive_pit,
    predictive_pit_from_scores,
)

__all__ = [
    'comparison',
    'coverage_from_scores',
    'distance_from_scores',
    'legend',
    'location_scale',
    'location_scale_from_scores',
    'marginal',
    'posterior_coverage',
    'posterior_pit',
    'posterior_pit_from_scores',
    'predictive_check',
    'predictive_check_from_scores',
    'predictive_coverage',
    'predictive_pit',
    'predictive_pit_from_scores',
    'recovery',
    'recovery_from_scores',
    'w1_distance',
]
