"""Plotting draws the outputs of the panels, each onto one matplotlib Axes."""

from bayesvet.plotting.agreement import agreement
from bayesvet.plotting.correctness import coverage, recovery, sbc
from bayesvet.plotting.layout import comparison, legend

__all__ = ['agreement', 'comparison', 'coverage', 'legend', 'recovery', 'sbc']
