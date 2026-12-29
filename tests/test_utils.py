"""The utils module's seams: the draws it refuses, the absent parameters it finds in draws, the
ECDF it computes and the kernel density estimates (KDEs) of a sample and of a pair, reflected at
each end of the values' range or the grid's, whichever lies further out.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bayesvet import utils


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(np.nan, id='NaN'),
        pytest.param(np.inf, id='+inf'),
        pytest.param(-np.inf, id='-inf'),
    ],
)
def test_a_non_finite_draw_of_a_present_parameter_raises(value: float) -> None:
    """`refuse_invalid` reads each posterior's sum, which any of them makes non-finite."""
    draws = np.zeros((1, 3, 2))  # (b, s, p)
    draws[0, 1, 0] = value
    ground_truth = np.zeros((1, 2))  # (b, p)
    with pytest.raises(ValueError, match='not finite'):
        utils.refuse_invalid(draws, ground_truth)


def test_chunks_of_shortlisted_parameters_find_the_absent_ones(monkeypatch) -> None:
    """Chunks of 1 of the 3 parameters whose first draw is NaN mark absent only the two whose every
    draw is NaN.
    """
    draws = np.random.default_rng(1).standard_normal((5, 20, 3))  # (b, s, p)
    draws[0, :, 1] = np.nan
    draws[3, :, 2] = np.nan
    draws[4, 0, 0] = np.nan
    monkeypatch.setattr(utils, 'CHUNK_VALUES', 20)
    expected = np.zeros((5, 3), dtype=bool)  # (b, p)
    expected[0, 1] = True
    expected[3, 2] = True
    np.testing.assert_array_equal(utils.find_absent_in_draws(draws), expected)


def _scipy_ecdf(
    values: np.ndarray,  # (b, p)
    grid: np.ndarray,  # (g,)
) -> np.ndarray:
    """SciPy's ECDF of each column's present values."""
    columns = []
    for column in values.T:
        present = column[~np.isnan(column)]
        columns += [stats.ecdf(present).cdf.evaluate(grid)]
    return np.stack(columns, axis=1)  # (g, p)


def test_each_column_of_the_ecdf_matches_scipy() -> None:
    """The values sit on the grid's points, where no other test puts them, so the match pins
    that a value counts at its own point.
    """
    values = np.random.default_rng(2).integers(0, 5, (8, 3)) / 4  # (b, p)
    values[[1, 4], 1] = np.nan
    grid = np.arange(5) / 4  # (g,)
    np.testing.assert_allclose(utils.compute_ecdf(values, grid), _scipy_ecdf(values, grid))


# =====================================================================================
# kernel density estimate
# =====================================================================================

VALUES = np.random.default_rng(3).standard_normal(500)  # (s,)

WEIGHTS = np.random.default_rng(4).uniform(0.5, 1.5, 500)  # (s,)


@pytest.mark.parametrize(
    ('values', 'weights', 'margin'),
    [
        pytest.param(
            np.random.default_rng(5).exponential(size=500),
            WEIGHTS,
            0.0,
            id='values piled near 0 lose no mass below the lowest',
        ),
        pytest.param(
            VALUES[:30],
            None,
            1.0,
            id='a few values on a wider grid count no mass twice',
        ),
    ],
)
def test_the_kde_holds_a_mass_of_about_1_over_the_grid(
    values: np.ndarray,  # (s,)
    weights: np.ndarray | None,  # (s,)
    margin: float,
) -> None:
    """A KDE without reflection loses the share its kernels spill past the grid's ends. One
    reflected at the values' range inside a wider grid counts that share twice, beyond the range
    and mirrored back inside it.
    """
    grid = np.linspace(values.min() - margin, values.max() + margin, 10_001)  # (g,)
    mass = np.trapezoid(utils.compute_kde(values, grid, weights), grid)
    assert mass == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize('weights', [None, WEIGHTS], ids=['unweighted', 'weighted'])
@pytest.mark.parametrize('factor', [None, 0.1], ids=['own bandwidth', 'given bandwidth'])
def test_the_kde_matches_scipy_away_from_both_ends(
    factor: float | None,
    weights: np.ndarray | None,  # (s,)
) -> None:
    """Repeated values share a single kernel, so the sample repeats some. The mirror images add
    nothing eight bandwidths from either end.
    """
    values = np.round(VALUES, 1)  # (s,)
    kde = stats.gaussian_kde(values, bw_method=factor, weights=weights)
    bandwidth = np.sqrt(kde.covariance[0, 0])
    grid = np.linspace(values.min() + 8 * bandwidth, values.max() - 8 * bandwidth, 50)  # (g,)
    given = None if factor is None else bandwidth
    densities = utils.compute_kde(values, grid, weights, given)  # (g,)
    np.testing.assert_allclose(densities, kde(grid), rtol=1e-12)


def test_a_pairs_kde_matches_scipy_on_a_grid_inside_the_draws() -> None:
    """The draws end several bandwidths beyond the grid, so no mirror image adds to it. Folding at
    the ends of the grid instead would raise the density there.
    """
    pair = np.random.default_rng(6).standard_normal((500, 2))  # (s, 2)
    x = np.linspace(-0.5, 0.5, 20)  # (g,)
    y = np.linspace(0.0, 0.5, 10)  # (g',)
    points = np.stack(np.meshgrid(x, y)).reshape(2, -1)  # (2, g' * g)
    expected = stats.gaussian_kde(pair.T, weights=WEIGHTS)(points).reshape(10, 20)  # (g', g)
    np.testing.assert_allclose(utils.compute_pair_kde(pair, x, y, WEIGHTS), expected)


def test_a_pairs_kde_holds_a_mass_of_about_1_over_the_grid() -> None:
    """Both parameters pile up near 0, so without reflection at either, the KDE would lose the share
    that its kernels spill below 0.
    """
    pair = np.random.default_rng(7).exponential(size=(500, 2))  # (s, 2)
    x, y = [np.linspace(values.min(), values.max(), 200) for values in pair.T]  # (g,) each
    densities = utils.compute_pair_kde(pair, x, y, WEIGHTS)  # (g, g)
    mass = np.trapezoid(np.trapezoid(densities, x), y)
    assert mass == pytest.approx(1.0, abs=1e-3)
