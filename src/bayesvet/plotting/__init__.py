"""Plotting draws the outputs of the panels, each onto one matplotlib Axes."""

from bayesvet.plotting.correctness import coverage, sbc
from bayesvet.plotting.layout import comparison, legend

__all__ = ['comparison', 'coverage', 'legend', 'sbc']
