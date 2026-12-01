"""Tests that hold before the first metric exists."""


def test_the_package_imports():
    # CI installs the package on each system and Python, and pytest fails on an empty suite.
    import bayesvet  # noqa: F401
