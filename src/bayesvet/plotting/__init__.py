"""Plotting draws the outputs of the panels, or scores the draws first, onto one matplotlib
Axes each.
"""

from bayesvet.plotting.agreement import (
    distance,
    location_scale,
    marginal,
    plot_location_scale,
    plot_marginal,
    plot_w1_distance,
)
from bayesvet.plotting.correctness import (
    coverage,
    plot_coverage,
    plot_posterior_pit,
    plot_recovery,
    posterior_pit,
    recovery,
)
from bayesvet.plotting.layout import comparison, legend
from bayesvet.plotting.prediction import (
    plot_predictive_check,
    plot_predictive_coverage,
    plot_predictive_pit,
    predictive_check,
    predictive_pit,
)

__all__ = [
    'comparison',
    'coverage',
    'distance',
    'legend',
    'location_scale',
    'marginal',
    'plot_coverage',
    'plot_location_scale',
    'plot_marginal',
    'plot_posterior_pit',
    'plot_predictive_check',
    'plot_predictive_coverage',
    'plot_predictive_pit',
    'plot_recovery',
    'plot_w1_distance',
    'posterior_pit',
    'predictive_check',
    'predictive_pit',
    'recovery',
]
